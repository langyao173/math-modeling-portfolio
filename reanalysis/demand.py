"""Planning levels when shortages and excess stock carry different costs."""
import numpy as np
import pandas as pd

from trend import arrays, DATA, GROUPS, H, OUT, weight

PRICES = [(1, 9), (1, 3), (1, 2), (1, 1), (2, 1), (3, 1), (9, 1)]


def coefficient(y, centre, step, under, over):
    """Minimise asymmetric percentage loss along centre + coefficient * step."""
    # For a decreasing forecast, the left slope uses the cost of excess.
    y, centre, step = np.broadcast_arrays(y, centre, step)
    move = step != 0
    if not np.any(move):
        return 0.0
    w = np.abs(step[move]) / y[move]
    roots = (y[move] - centre[move]) / step[move]
    left = (w * np.where(step[move] > 0, under, over)).sum()
    order = np.argsort(roots)
    rank = np.searchsorted(np.cumsum(w[order]), left / (under + over))
    return roots[order[rank]]


def loss(y, q, under, over):
    return ((under * np.maximum(y-q, 0) + over * np.maximum(q-y, 0))
            / ((under + over) * y)).mean(axis=1)


def main():
    tables = [pd.read_csv(DATA / f"e3_demographic_L{k}_windows.csv.gz") for k in (5, 7)]
    truth = tables[1].query("method=='naive'").pivot(index="sid", columns="h", values="actual")
    y = truth.to_numpy()
    x, (step, _), pattern = arrays(tables, truth.index)
    scale = x * np.sqrt(H)
    arima = tables[1].query("method=='ARIMA'").pivot(
        index="sid", columns="h", values="forecast").loc[truth.index].to_numpy()
    folds = np.random.default_rng(20261227).permutation(len(y)) % 5
    paths, coefficients = [], []
    for fold in range(5):
        hold = folds == fold
        cal = folds == (fold + 1) % 5
        train = ~(hold | cal)
        centre = np.broadcast_to(x, y.shape).copy()
        for label in GROUPS:
            use = pattern == label
            fit = use & train
            centre[use] += weight(y[fit], x[fit], step[fit]) * step[use]
        for under, over in PRICES:
            direct = np.broadcast_to(x, y.shape).copy()
            separate = direct.copy()
            for label in GROUPS:
                group = pattern == label
                for name, use in [("both", group), ("rising", group & (step[:, 0] > 0)),
                                  ("falling", group & (step[:, 0] < 0))]:
                    fit = use & train
                    a = coefficient(y[fit], x[fit], step[fit], under, over)
                    a = np.clip(a, 0, 1)
                    target = direct if name == "both" else separate
                    target[use] += a * step[use]
                    coefficients.append((fold, under, over, label, name, fit.sum(), a))
            if under == over:
                np.testing.assert_allclose(centre, direct)
            scores = {"symmetric": centre, "priced": direct, "by_sign": separate}
            for name, base in [("level", x), ("trend", centre), ("arima", arima)]:
                b = coefficient(y[cal], base[cal], scale[cal], under, over)
                scores[name + "_reserve"] = np.maximum(0, base + b * scale)
                coefficients.append((fold, under, over, "all", name, cal.sum(), b))
            frame = pd.DataFrame({"sid": truth.index[hold], "fold": fold, "pattern": pattern[hold],
                                  "under": under, "over": over})
            for name, forecast in scores.items():
                frame[name] = loss(y[hold], forecast[hold], under, over)
            paths.append(frame)
    data = pd.concat(paths, ignore_index=True)
    coeff = pd.DataFrame(coefficients, columns=["fold", "under", "over", "pattern", "rule", "n", "estimate"])
    assert len(data) == 1088 * len(PRICES) and not data.duplicated(["under", "over", "sid"]).any()
    stats = data.groupby(["under", "over"], sort=False)[list(scores)].mean().reset_index()
    for label, df in [("paths", data), ("coefficients", coeff), ("scores", stats)]:
        df.to_csv(OUT / f"demand_{label}.csv", index=False, float_format="%.12g", lineterminator="\n")
    print(stats.round(6).to_string(index=False))


if __name__ == "__main__":
    main()
