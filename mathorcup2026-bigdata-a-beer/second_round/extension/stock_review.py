"""Compare information-based menus and top-ten detection policies on the same batches."""
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from acquire import AssayModel, value
from stock import RESULTS, TRIPLES, ORDERS, inputs, splits, levels, residual_law, ratios, indices, write


def training_menu(x, y, routine, styles):
    # All six scenarios stay in the outer training set. Stress the full fit
    # with five fits omitting whole groups of styles.
    full = AssayModel(x, y.max(1, keepdims=True))
    q = ratios(levels(*residual_law(full, routine)))
    fits = [q.max(1)]
    for tr, _ in GroupKFold(5).split(x, groups=styles):
        model = AssayModel(x[tr], y[tr].max(1, keepdims=True))
        fits.append(ratios(levels(*residual_law(model, routine))).max(1))
    worst = np.min(fits, axis=0)
    t = worst.argmax()
    robust = TRIPLES[t, ORDERS[q[t].argmax()]]
    return full, indices(q), robust, worst[t]


def start(model, routine, measurements):
    observed = model.transform(measurements)
    fixed = observed.copy()
    fixed[:, ~routine] = np.nan
    p, signal = zip(*(model.conditional(row)[:2] for row in fixed))
    return observed, fixed, np.array(p), np.stack(signal)


def run(model, routine, batch, width, sequence, one_type):
    """One request per beer in a round. All outcomes are read after dispatch."""
    observed, initial, prior, original = batch
    extra = np.flatnonzero(~routine)
    state, signal, risk = initial.copy(), original[:, extra].copy(), prior.copy()
    attempts = np.zeros(len(risk), dtype=int)
    tried = np.zeros(signal.shape[:2], dtype=bool)
    log = []
    for step in range(25//width):
        permitted = ~tried & (attempts[:, None] < 3)
        if sequence is not None:
            permitted &= np.arange(len(extra))[None, :] == sequence[np.minimum(attempts, 2), None]
        reward = np.where(permitted, value(risk, signal, 10), -np.inf)
        if one_type:
            order = np.argsort(-reward, axis=0, kind="stable")[:width]
            j = np.take_along_axis(reward, order, axis=0).sum(0).argmax()
            request = [(a, j) for a in order[:, j]]
        else:
            best = reward.argmax(1)
            order = np.argsort(-reward.max(1), kind="stable")[:width]
            request = [(a, best[a]) for a in order]
        assert all(permitted[i, j] for i, j in request)
        for i, j in request:
            field = extra[j]
            old = risk[i]
            state[i, field] = observed[i, field]
            tries = attempts[i]+1
            attempts[i] = tries
            tried[i, j] = True
            returned = np.isfinite(state[i, field])
            if returned:
                risk[i], after, _ = model.conditional(state[i])
                signal[i] = after[extra]
            log.append((step+1, i, field, tries, returned, old, risk[i], reward[i, j]))
    assert tried.sum() == 25 and attempts.max() <= 3
    return risk, log


def one_assay(batch, routine, field, model):
    """Exploratory screen. The same single assay is used on 25 distinct beers."""
    observed, _, prior, original = batch
    scores = prior.copy()
    pending = np.ones(len(scores), dtype=bool)
    chosen, requests = [], []
    for _ in range(5):
        reward = value(scores, original[:, field:field+1], 10)[:, 0]
        send = np.argsort(-np.where(pending, reward, -np.inf), kind="stable")[:5]
        requests.extend(send)
        pending[send] = False
        for i in send:
            if np.isfinite(observed[i, field]):
                row = np.where(routine, observed[i], np.nan)
                row[field] = observed[i, field]
                scores[i] = model.conditional(row)[0]
        chosen.append(top(scores))
    return chosen, requests


def top(s):
    return np.argsort(-s, kind="stable")[:10]


def main():
    meta, routine, x, y, folds, styles = inputs()
    fields = meta.index.to_numpy()
    extra = np.flatnonzero(~routine)
    actions, batches, menus, screen = [], [], [], []
    for key, tr, te in splits(folds, styles):
        binary, order, robust, guarantee = training_menu(x[tr], y[tr], routine, styles[tr])
        menus.append(dict(**key, local=" ".join(map(str, fields[extra[order]])),
                          robust=" ".join(map(str, fields[extra[robust]])), guarantee=guarantee))
        outcomes = y[te].max(1) >= 1.5
        for name, model in [("binary", binary), ("descriptor", AssayModel(x[tr], y[tr]))]:
            batch = start(model, routine, x[te])
            before = top(batch[2])
            for rule, sequence in [("unrestricted", None), ("local", order), ("robust", robust)]:
                for width, single in [(1, False), (5, False), (5, True)]:
                    label = dict(**key, model=name, rule=rule, width=width, same_assay=single)
                    risk, log = run(model, routine, batch, width, sequence, single)
                    chosen = top(risk)
                    batches.append(dict(**label, routine=outcomes[before].sum(), hits=outcomes[chosen].sum(),
                                        returned=sum(row[4] for row in log),
                                        samples=len({row[1] for row in log}),
                                        assays=len({row[2] for row in log}),
                                        list_before=" ".join(map(str, te[before])),
                                        list_after=" ".join(map(str, te[chosen]))))
                    for step, i, col, depth, ok, old, new, score in log:
                        actions.append(dict(**label, step=step, item=te[i], field=fields[col],
                                            depth=depth, returned=ok, prior=old, posterior=new, gain=score))
            if name == "descriptor":
                for field in extra:
                    reviews, tests = one_assay(batch, routine, field, model)
                    for step, review in enumerate(reviews, 1):
                        sent = te[tests[5*(step-1):5*step]]
                        screen.append(dict(**key, assay=fields[field], round=step,
                                           requests=" ".join(map(str, sent)),
                                           reviews=" ".join(map(str, te[review])),
                                           hits=outcomes[review].sum()))
        print(key, flush=True)
    block = pd.DataFrame(batches)
    design = ["layout", "model", "rule", "width", "same_assay"]
    totals = block.groupby(design+["repeat"])[["routine", "hits", "returned", "samples", "assays"]].sum()
    summary = totals.groupby(design).mean().reset_index()
    single = pd.DataFrame(screen)
    screen_totals = single.groupby(["layout", "assay", "round"]).hits.sum()/3
    action_frame = pd.DataFrame(actions)
    write(summary, "summary")
    write(totals.reset_index(), "totals")
    write(block, "batches")
    write(pd.DataFrame(menus), "training_menus")
    action_frame.to_csv(RESULTS/"actions.csv.gz", index=False, float_format="%.12g", lineterminator="\n",
                        compression={"method": "gzip", "mtime": 0})
    write(single, "screen")
    write(screen_totals.reset_index(), "screen_totals")
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    RESULTS.mkdir(exist_ok=True)
    main()
