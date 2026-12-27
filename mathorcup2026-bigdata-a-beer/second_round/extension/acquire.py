"""Choose a beer AND its next assay by the expected number of new review hits."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import ndtri, softmax

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/extension"
# Quadrature for the univariate conditional innovation under the null class.
GRID = np.linspace(-9, 9, 181)
MASS = np.exp(-.5 * GRID**2)
MASS /= MASS.sum()
STEPS = (0, 10, 25, 50, 100)
MAX_PER_ITEM = 3


class AssayModel:
    def __init__(self, x, descriptors):
        """Estimate a common covariance and shrunken means for six classes."""
        self.reference = [np.sort(t[np.isfinite(t)]) for t in x.T]
        z = np.nan_to_num(self.transform(x))
        # A positive with multiple marks belongs to its largest raw descriptor.
        # The definition of the union is unchanged. Ties follow the column order.
        labels = np.where(descriptors.max(1) >= 1.5, descriptors.argmax(1)+1, 0)
        counts = np.bincount(labels, minlength=6)
        keep = np.flatnonzero(counts)
        assert keep[0] == 0
        self.prior = counts[keep] / len(x)
        self.means = np.stack([z[labels == g].sum(0) / (counts[g] + 20) for g in keep])
        self.cov = .5*np.cov(z, rowvar=False) + .5*np.eye(x.shape[1])

    def transform(self, x):
        z = np.empty_like(x, dtype=float)
        for j, ref in enumerate(self.reference):
            rank = .5*(np.searchsorted(ref, x[:, j]) + np.searchsorted(ref, x[:, j], side="right"))
            z[:, j] = ndtri((rank+.5) / (len(ref)+1))
        z[~np.isfinite(x)] = np.nan
        return z

    def conditional(self, observed):
        """Return class probabilities and conditional density ratios for all candidate fields."""
        seen = np.isfinite(observed)
        cross = np.linalg.solve(self.cov[np.ix_(seen, seen)], self.cov[seen])
        z = observed[seen]
        mu = self.means[:, seen]
        logit = np.log(self.prior) + np.sum((z - .5*mu) *
                    np.linalg.solve(self.cov[np.ix_(seen, seen)], mu.T).T, axis=1)
        weight = softmax(logit)
        conditional_mu = self.means + (z - mu) @ cross
        scale = np.sqrt(np.maximum(1e-12, np.diag(self.cov) - (self.cov[seen]*cross).sum(0)))
        shift = (conditional_mu[1:] - conditional_mu[0]) / scale
        shift[:, seen] = 0.
        likelihood = np.exp(shift[:, :, None]*GRID - .5*shift[:, :, None]**2)
        signal = np.einsum("g,gjt->jt", weight[1:], likelihood)
        dispersion = weight[1:] @ (shift**2)
        return 1-weight[0], signal, dispersion


def outside(scores, k):
    """The k-th largest among all other beers is the price of displacing one."""
    ordered = np.sort(scores)[::-1]
    return np.where(scores >= ordered[k-1], ordered[k], ordered[k-1])


def value(scores, signal, k):
    price = outside(scores, k)
    signed = ((1-price)[:, None, None]*signal - ((1-scores)*price)[:, None, None])
    # Integrate only the tail on which the review decision changes. This
    # avoids subtracting two nearly equal posterior utilities.
    flip = np.where((scores >= price)[:, None, None], -1., 1.)
    return np.maximum(0, flip*signed) @ MASS


def acquire(model, initial, query, k, rule, seed):
    """Only query(i,j) is allowed to read an as-yet unobserved assay."""
    state = initial.copy()
    n, p = state.shape
    attempts = np.zeros(n, int)
    used = np.isfinite(state)
    records = []
    snapshots = {}
    scores = np.zeros(n)
    likelihood = np.empty((n, p, len(GRID)))
    separation = np.zeros((n, p))
    rng = np.random.default_rng(seed)

    def update(i):
        scores[i], likelihood[i], separation[i] = model.conditional(state[i])

    for i in range(n):
        update(i)
    frozen = value(scores, likelihood, k)
    snapshots[0] = scores.copy()
    for step in range(1, max(STEPS)+1):
        allowed = ~used & (attempts[:, None] < MAX_PER_ITEM)
        if rule == "adaptive":
            benefit = value(scores, likelihood, k)
        elif rule == "frozen":
            benefit = frozen
        elif rule == "random":
            benefit = rng.random((n, p))
        elif rule in ("boundary", "risk"):
            priority = -np.abs(scores - outside(scores, k)) if rule == "boundary" else scores
            row = np.argmax(np.where(allowed.any(1), priority, -np.inf))
            benefit = np.full_like(separation, -np.inf)
            benefit[row] = separation[row]
        else:
            raise ValueError(rule)
        i, j = np.unravel_index(np.argmax(np.where(allowed, benefit, -np.inf)), allowed.shape)
        assert allowed[i, j]
        before = scores[i]
        price = outside(scores, k)[i]
        used[i, j] = True
        attempts[i] += 1
        state[i, j] = query(i, j)
        if np.isfinite(state[i, j]):
            update(i)
        if rule != "random":
            records.append((step, i, j, before, price, scores[i], bool(np.isfinite(state[i, j])),
                            benefit[i, j] if rule == "adaptive" else np.nan))
        if step in STEPS:
            snapshots[step] = scores.copy()
    return snapshots, records


def run(data, rep):
    base = ~data["blocks"]["blk_routine23"]
    fields = np.flatnonzero(~data["blocks"]["blk_calibrated70"])
    routine = base[fields]
    assert len(fields) == 70 and routine.sum() == base.sum() == 23
    y = data["raw"][:, data["fj"]]
    folds = data["folds"][f"rep{rep}"].to_numpy()
    scores, actions = [], []
    for f in range(5):
        tr, te = np.flatnonzero(folds != f), np.flatnonzero(folds == f)
        x = data["X"][:, fields]
        model = AssayModel(x[tr], y[tr])
        observed = model.transform(x[te])
        initial = observed.copy()
        initial[:, ~routine] = np.nan
        assert np.isfinite(initial[:, routine]).all()
        full = np.array([model.conditional(row)[0] for row in observed])
        for k in (5, 10, 15):
            def record(rule, draw, step, p):
                scores.append(pd.DataFrame(dict(repeat=rep, fold=f, slots=k, rule=rule, draw=draw,
                                                queries=step, item=te, score=p)))

            record("all", 0, 50*47, full)
            for rule in ["adaptive", "frozen", "boundary", "risk", "random"]:
                for draw in range(10 if rule == "random" else 1):
                    history, log = acquire(model, initial, lambda i, j: observed[i, j],
                                           k, rule, 20261227+1000*rep+100*f+draw)
                    if rule == "adaptive":
                        record("routine", 0, 0, history[0])
                    for step, p in history.items():
                        if step:
                            record(rule, draw, step, p)
                    for step, i, j, prev, threshold, post, returned, expected in log:
                        actions.append(dict(repeat=rep, fold=f, slots=k, rule=rule, step=step,
                                            item=te[i], assay=fields[j], prior=prev, cutoff=threshold,
                                            posterior=post, returned=returned, expected=expected))
        print("repeat", rep, "fold", f, flush=True)
    return pd.concat(scores), pd.DataFrame(actions)


def style_split(styles, rep):
    """Partition entire style groups using counts alone, keeping batches of 50."""
    names, inverse, size = np.unique(styles, return_inverse=True, return_counts=True)
    rng = np.random.default_rng(20261229+rep)
    order = sorted(rng.permutation(len(names)), key=lambda g: -(size[g]//6))
    placement = np.zeros(len(names), dtype=int)
    free = [50]*5
    failed = set()

    def pack(pos):
        if pos == len(names):
            return True
        state = tuple(sorted(free))
        if state in failed:
            return False
        g = order[pos]
        tried = set()
        for f, room in enumerate(free):
            if room >= size[g] and room not in tried:
                tried.add(room)
                free[f] -= size[g]
                placement[g] = f
                if pack(pos+1):
                    return True
                free[f] += size[g]
        failed.add(state)
        return False

    if not pack(0):
        raise ValueError("No style partition into five batches of fifty.")
    assert not any(free)
    return placement[inverse]


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "code"))
    from q2_eval import prepare
    data = prepare()
    styles = np.asarray(data["D"]["style"])
    dest = ROOT / "q2/acquisition"
    dest.mkdir(exist_ok=True, parents=True)
    for layout in ["original", "style"]:
        for rep in range(3):
            if layout == "style":
                data["folds"][f"rep{rep}"] = style_split(styles, rep)
            for name, frame in zip(["scores", "actions"], run(data, rep)):
                frame.to_csv(dest / f"{layout}_{name}_{rep}.csv", index=False,
                             float_format="%.12g", lineterminator="\n")
    pd.DataFrame({"item": np.arange(len(styles)), "style_group": np.unique(styles, return_inverse=True)[1],
                  **{f"rep{r}": data["folds"][f"rep{r}"].to_numpy() for r in range(3)}}).to_csv(
                      dest / "style_folds.csv", index=False, lineterminator="\n")
