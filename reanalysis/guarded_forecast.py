"""How much fast adaptation fits the same pathwise regret budget as the 1/6 mixture?"""
from itertools import product

import numpy as np
import pandas as pd

from tournament import inputs, scores, OUT, MAX_GAMES


def normalise(logw):
    w = np.exp(logw-logw.max())
    return w/w.sum()


def step(p, history, spent):
    """All quantities here precede the current date's results, including the feasible share."""
    m, k, _ = p.shape
    safe = np.einsum("j,ijk->ik",normalise(-history/MAX_GAMES),p)
    fast = np.einsum("j,ijk->ik",normalise(-history),p)
    outcomes = np.array(list(product(range(3),repeat=m)))
    rows = np.arange(m)
    # One bound for each possible vector of results. Each sublevel set in [0,1]
    # is an interval containing zero, even when the loss first decreases.
    new = history - np.log(p[rows,:,outcomes]).sum(axis=1)
    cap = MAX_GAMES*(np.log(k)-np.logaddexp.reduce(-new/MAX_GAMES,axis=1))-spent
    origin = safe[rows,outcomes]
    direction = fast[rows,outcomes]-origin

    def excess(share):
        return -np.log(origin+share*direction).sum(axis=1)-cap

    assert excess(0).max() <= 1e-10
    lo, hi = 0., 1.
    if excess(hi).max() <= 0:
        lo = 1.
    else:
        for _ in range(52):
            x = (lo+hi)/2
            if excess(x).max() <= 0:
                lo = x
            else:
                hi = x
    return safe+lo*(fast-safe), lo, -excess(lo).max(), -excess(1.).max()


def walk(cal, p, reset):
    k = p.shape[1]
    probabilities = np.empty((len(cal),3))
    history = np.zeros(k)
    spent = 0.
    previous, rows = None, []
    for date,g in cal.groupby("date"):
        year = g.year.iat[0]
        if reset and year != previous:
            history.fill(0.)
            spent = 0.
        previous = year
        idx = g.index.to_numpy()
        q, share, slack, fast_slack = step(p[idx],history,spent)
        probabilities[idx] = q
        y = g.y.to_numpy()
        spent -= np.log(q[np.arange(len(g)),y]).sum()
        history -= np.log(p[idx,:,y]).sum(axis=0)
        balance = MAX_GAMES*(np.log(k)-np.logaddexp.reduce(-history/MAX_GAMES))-spent
        assert balance >= -1e-10 and spent-min(history) <= MAX_GAMES*np.log(k)+1e-10
        rows.append(dict(date=date,games=len(idx),possible=3**len(g),share=share,
                         worst_remaining=slack,unrestricted_remaining=fast_slack,after=balance,
                         cumulative_loss=spent,regret=spent-min(history)))
    return probabilities, pd.DataFrame(rows)


if __name__ == "__main__":
    calendar, _, all_prob = inputs()
    paths, predictions = [], []
    for k in [2,6]:
        for reset in [True,False]:
            name = f"{k}_guarded_" + ("reset" if reset else "carry")
            result, log = walk(calendar,all_prob[:,:k],reset)
            paths.append(log.assign(method=name))
            predictions.append(scores(calendar,result,name))
    pred = pd.concat(predictions,ignore_index=True)
    dates = pd.concat(paths,ignore_index=True)
    metrics = pred.groupby("method")[["log_loss","brier","rps","accuracy"]].mean()
    metrics = metrics.join(pred.groupby(["method","year"]).log_loss.mean().unstack())
    metrics["dates_full"] = dates.share.eq(1).groupby(dates.method).sum()
    metrics["max_regret"] = dates.groupby("method").regret.max()
    print(metrics.round(6).to_string())
    for stem,frame in [("paths",dates),("predictions",pred),("scores",metrics.reset_index())]:
        frame.to_csv(OUT/f"guarded_{stem}.csv",index=False,float_format="%.14g",lineterminator="\n")
