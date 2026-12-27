"""Select a simultaneous set of assays before any outcome on the plate is known."""
import sys

import numpy as np
import pandas as pd

from acquire import AssayModel, MASS, MAX_PER_ITEM, ROOT, style_split, value

K = 10
REQUESTS = 25


def distributions(scores, signal):
    # The predictive law is a mixture under the null-class quadrature measure.
    denominator = (1-scores[:, None, None]) + signal
    probability = signal/denominator
    mass = denominator*MASS
    mass /= mass.sum(axis=-1, keepdims=True)
    return probability, mass


def pending_gain(fixed, pending, p, q, weights, k):
    """Expected marginal gain for candidates belonging to beers still fixed.

    Pending scores are independent across beers conditional on the fitted model.
    For t below p, removing the candidate subtracts one deterministic exceedance.
    For t above p, it subtracts none. Thus only two integrated curves are needed.
    """
    grid = np.unique(np.concatenate(([0., 1.], fixed, *(x for x, _ in pending))))
    t = grid[:-1]
    count = (fixed[:, None] > t).sum(axis=0)
    # Probability that exactly j random scores exceed t, truncated above k.
    coeff = np.zeros((k+1, t.size))
    coeff[0] = 1.
    for x, mass in pending:
        order = np.argsort(x)
        below = np.r_[0., mass[order].cumsum()][np.searchsorted(x[order], t, side="right")]
        below = below.clip(0, 1)
        coeff[1:] = coeff[1:]*below + coeff[:-1]*(1-below)
        coeff[0] *= below
    cdf = np.vstack([np.zeros(t.size), coeff.cumsum(axis=0)])

    def integral(limit):
        prob = cdf[limit.clip(0, k+1), np.arange(t.size)]
        return np.r_[0., np.cumsum(prob*np.diff(grid))]

    down = integral(k+1-count)
    up = integral(k-count)
    # Integral from p to Q. A negative change uses the first curve.
    p = p[:, None]
    gain = np.where(q < p, np.interp(q, grid, down)-np.interp(p, grid, down),
                    np.interp(q, grid, up)-np.interp(p, grid, up))
    return (weights*gain).sum(axis=-1)


def select(scores, signal, allowed, width, rule):
    if rule in ("single_sum", "single_joint"):
        # Compare one plate proposal per assay. Each proposal uses its best
        # distinct samples by single-test value before considering any returns.
        gains = np.where(allowed, value(scores, signal, K), -np.inf)
        proposed = np.argsort(-gains, axis=0, kind="stable")[:width]
        prices = np.take_along_axis(gains, proposed, axis=0)
        if rule == "single_sum":
            j = prices.sum(axis=0).argmax()
            assert np.isfinite(prices[:,j]).all()
            return [(i, j, gains[i,j]) for i in proposed[:,j]]
        probability, mass = distributions(scores, signal)
        offers = []
        for j in np.flatnonzero(np.isfinite(prices).all(axis=0)):
            fixed = np.ones(len(scores), bool)
            pending, plate = [], []
            for a in proposed[:,j]:
                delta, = pending_gain(scores[fixed], pending, scores[[a]], probability[[a],j], mass[[a],j], K)
                plate.append((a,j,delta))
                fixed[a] = False
                pending.append((probability[a,j], mass[a,j]))
            offers.append(plate)
        return max(offers, key=lambda plate: sum(x[2] for x in plate))
    if rule == "individual":
        gains = np.where(allowed, value(scores, signal, K), -np.inf)
        fields = gains.argmax(axis=1)
        best = gains.max(axis=1)
        top = np.argsort(-best, kind="stable")[:width]
        assert np.isfinite(best[top]).all()
        return [(i, fields[i], best[i]) for i in top]
    assert rule == "joint"
    probability, mass = distributions(scores, signal)
    fixed = np.ones(len(scores), bool)
    pending = []
    selected = []
    for _ in range(width):
        i, j = np.where(allowed & fixed[:, None])
        gains = pending_gain(scores[fixed], pending, scores[i], probability[i,j], mass[i,j], K)
        pos = np.argmax(gains)
        a, b = i[pos], j[pos]
        selected.append((a, b, gains[pos]))
        fixed[a] = False
        pending.append((probability[a,b], mass[a,b]))
    return selected


def run(model, initial, query, width, rule):
    state = initial.copy()
    used = np.isfinite(state)
    tries = np.zeros(len(state), int)
    scores = np.empty(len(state))
    signal = np.empty((*state.shape, len(MASS)))

    def update(i):
        scores[i], signal[i], _ = model.conditional(state[i])

    for i in range(len(state)):
        update(i)
    actions = []
    assert REQUESTS % width == 0
    for plate in range(1, REQUESTS//width+1):
        allowed = ~used & (tries[:,None] < MAX_PER_ITEM)
        batch = select(scores, signal, allowed, width, rule)
        assert len({i for i, _, _ in batch}) == width
        # The entire plate has been committed before the first query.
        for order, (i, j, gain) in enumerate(batch, 1):
            assert allowed[i,j]
            used[i,j] = True
            tries[i] += 1
            before = scores[i]
            state[i,j] = query(i,j)
            returned = np.isfinite(state[i,j])
            if returned:
                update(i)
            actions.append((plate, order, i, j, before, scores[i], gain, returned))
    return actions


def experiment(data):
    routine_mask = ~data["blocks"]["blk_routine23"]
    fields = np.flatnonzero(~data["blocks"]["blk_calibrated70"])
    routine = routine_mask[fields]
    assert len(fields) == 70 and routine.sum() == 23
    x, y = data["X"][:, fields], data["raw"][:, data["fj"]]
    records = []
    for layout in ["original", "style"]:
        for rep in range(3):
            folds = (data["folds"][f"rep{rep}"].to_numpy() if layout == "original" else
                     style_split(np.asarray(data["D"]["style"]), rep))
            for f in range(5):
                tr, te = np.flatnonzero(folds != f), np.flatnonzero(folds == f)
                model = AssayModel(x[tr], y[tr])
                observed = model.transform(x[te])
                initial = observed.copy()
                initial[:, ~routine] = np.nan
                assert np.isfinite(initial[:, routine]).all()
                for width, rule in [(1,"individual"), (5,"individual"), (5,"joint"),
                                    (25,"individual"), (25,"joint"), (5,"single_sum"), (5,"single_joint")]:
                    log = run(model, initial, lambda i,j: observed[i,j], width, rule)
                    for plate, pos, i, j, old, new, gain, ok in log:
                        records.append(dict(layout=layout, repeat=rep, fold=f, width=width, rule=rule,
                                            plate=plate, position=pos, item=te[i], assay=fields[j],
                                            prior=old, posterior=new, gain=gain, returned=ok))
                print(layout, rep, f, flush=True)
    return pd.DataFrame(records)


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT/"code"))
    from q2_eval import prepare
    actions = experiment(prepare())
    folder = ROOT/"q2/acquisition"
    folder.mkdir(exist_ok=True, parents=True)
    actions.to_csv(folder/"plates.csv", index=False, float_format="%.12g", lineterminator="\n")
