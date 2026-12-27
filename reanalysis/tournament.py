"""Daily probability pools and a retrospective minimax blend for the World Cup forecasts."""
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent / "results"
STUDY = OUT.parents[1] / "apmcm2026-llm-a-worldcup"
REFIT = "contest features, refit"
COMBINED = "combined logit (contest features + Elo)"
PROB = ["p_home", "p_draw", "p_away"]
YEARS = (2018, 2022, 2026)
MAX_GAMES = 6


def inputs():
    calendar = pd.read_csv(STUDY / "data/external/international_results.csv")
    calendar = calendar[calendar.tournament == "FIFA World Cup"].sort_values("date", kind="stable")
    calendar["year"] = calendar.date.str[:4].astype(int)
    calendar = calendar[calendar.year.isin(YEARS)].copy()
    calendar["match"] = calendar.groupby("year").cumcount()
    assert calendar.groupby("year").size().tolist() == [64, 64, 104]
    assert calendar.groupby("date").size().max() == MAX_GAMES
    result = np.sign(calendar.home_score - calendar.away_score)
    calendar["y"] = (1 - result).astype(int)
    cols = ["year", "match", "date", "y"]
    calendar = calendar[cols].reset_index(drop=True)
    raw = pd.read_csv(STUDY / "results/extension/e2_match_level_predictions.csv")
    names = [REFIT, COMBINED] + sorted(set(raw.model) - {REFIT, COMBINED})
    models = []
    for name in names:
        table = calendar.merge(raw[raw.model == name], on=["year", "match", "y"], validate="1:1", how="left")
        models.append(table[PROB].to_numpy())
    p = np.stack(models, axis=1)
    assert p.shape == (232, 6, 3) and (p > 0).all()
    np.testing.assert_allclose(p.sum(axis=2), 1, atol=1e-12, rtol=0)
    return calendar, names, p


def forecast(cal, p, rate, reset):
    """Predict the entire date first. Outcomes from that date enter only the weight update."""
    k = p.shape[1]
    weights = np.full(k, 1/k)
    predicted = np.empty((len(cal), 3))
    weights_used = np.empty(p.shape[:2])
    audit = []
    previous = None
    for day, part in cal.groupby("date"):
        year = part.year.iloc[0]
        if reset and year != previous:
            weights.fill(1/k)
        previous = year
        ix = part.index.to_numpy()
        weights_used[ix] = weights
        predicted[ix] = np.einsum("j,ijk->ik", weights, p[ix])
        y = part.y.to_numpy()
        realised = p[ix, :, y]
        mix = predicted[ix, y]
        relative = (np.log(realised) - np.log(mix[:, None])).sum(axis=0)
        weights *= np.exp(rate*relative)
        z = weights.sum()
        weights /= z
        if rate <= 1/MAX_GAMES:
            assert z <= 1 + 1e-12
        audit.append(dict(date=day, games=len(ix), log_factor=np.log(z),
                          w_refit=weights_used[ix[0], 0], w_combined=weights_used[ix[0], 1],
                          post_refit=weights[0], post_combined=weights[1]))
    return predicted, weights_used, pd.DataFrame(audit)


def scores(cal, p, name):
    y = cal.y.to_numpy()
    err = p - np.eye(3)[y]
    return cal.assign(method=name, p_home=p[:, 0], p_draw=p[:, 1], p_away=p[:, 2],
                      log_loss=-np.log(p[np.arange(len(y)), y]),
                      brier=(err**2).sum(axis=1), rps=(np.cumsum(err, axis=1)[:, :2]**2).mean(axis=1),
                      accuracy=(p.argmax(axis=1) == y).astype(int))


def zero(fn):
    """Root of an increasing function with endpoint clipping."""
    lo, hi = 0., 1.
    if fn(lo) >= 0:
        return lo
    if fn(hi) <= 0:
        return hi
    for _ in range(55):
        mid = .5*(lo + hi)
        if fn(mid) < 0:
            lo = mid
        else:
            hi = mid
    return .5*(lo + hi)


def static_weights(cal, p):
    """Regret relative to each cup's best *continuous* mixture of the two forecasts."""
    pair = p[np.arange(len(cal)), :2, cal.y.to_numpy()]
    x, delta = pair[:, 0], pair[:, 1]-pair[:, 0]
    samples = [cal.year.to_numpy() == year for year in YEARS]

    def means(v):
        return np.array([v[m].mean() for m in samples])

    def loss(w):
        return means(-np.log(x + w*delta))

    def slope(w):
        return -delta/(x + w*delta)

    oracle = [zero(lambda w: means(slope(w))[j]) for j in range(3)]
    floor = np.array([loss(w)[j] for j, w in enumerate(oracle)])
    # The binding years on these data have opposite monotonicities.
    assert oracle[1:] == [0., 1.]
    robust = zero(lambda w: np.diff((loss(w)-floor)[[2, 1]]).item())
    regret = loss(robust) - floor
    assert abs(regret[1] - regret[2]) < 1e-12 and regret[0] < regret[1]
    weights = dict(refit=0., combined=1., half=.5, minimax=robust,
                   by_match=zero(lambda w: slope(w).mean()),
                   by_cup=zero(lambda w: means(slope(w)).mean()))
    rows = []
    for name, w in weights.items():
        for year, own, best, value in zip(YEARS, oracle, floor, loss(w)):
            rows.append(dict(method=name, weight=w, year=year, own_optimum=own, floor=best,
                             log_loss=value, regret=value-best))
    return pd.DataFrame(rows)


def analyse():
    cal, names, p = inputs()
    predictions = [scores(cal, p[:, j], name) for j, name in enumerate(names)]
    days = []
    for k in [2, 6]:
        for label, eta in [("half" if k == 2 else "uniform", 0.), ("bounded", 1/MAX_GAMES), ("full", 1.)]:
            for reset in ([False, True] if eta else [False]):
                name = f"{k}_{label}" + (("_reset" if reset else "_carry") if eta else "")
                mixed, _, log = forecast(cal, p[:, :k], eta, reset)
                predictions.append(scores(cal, mixed, name))
                days.append(log.assign(method=name))
    pred = pd.concat(predictions, ignore_index=True)
    cols = ["log_loss", "brier", "rps", "accuracy"]
    years = pred.groupby(["method", "year"])[cols].mean()
    by_match = pred.groupby("method")[cols].mean()
    per_cup = years.groupby("method").mean()
    summary = by_match.join(per_cup, rsuffix="_equal_cups").join(years.log_loss.unstack())
    return {"daily_scores": summary.reset_index(), "daily_predictions": pred,
            "daily_weights": pd.concat(days, ignore_index=True), "cup_regret": static_weights(cal, p)}


if __name__ == "__main__":
    tables = analyse()
    for stem, table in tables.items():
        table.to_csv(OUT / (stem + ".csv"), index=False, float_format="%.14g", lineterminator="\n")
    print(tables["daily_scores"].sort_values("log_loss").round(5).to_string(index=False))
    print(tables["cup_regret"].query("method == 'minimax'").round(8).to_string(index=False))
