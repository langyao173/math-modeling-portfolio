"""Set the simultaneous log-loss bound from the predictions available that day."""
import json
from itertools import product

import numpy as np
import pandas as pd
from scipy.optimize import linprog, minimize
from scipy.special import logsumexp, softmax, xlogy

from guarded_forecast import normalise
from tournament import inputs, OUT, scores, MAX_GAMES


def potential(loss, t):
    return t * (np.log(loss.shape[-1]) - logsumexp(-loss/t, axis=-1))


def slope(loss, t):
    w = softmax(-loss/t, axis=-1)
    return np.log(loss.shape[-1]) + xlogy(w, w).sum(axis=-1)


def decision(p, history, spent, last):
    m, k, _ = p.shape
    outcomes = np.array(list(product(range(3), repeat=m)))
    pick = np.arange(m)
    design = np.eye(3)[outcomes][:, :, :2].reshape(len(outcomes), 2*m)
    future = history - np.log(p[pick, :, outcomes]).sum(axis=1)
    fast = np.einsum("j,ijk->ik", normalise(-history), p)

    def excess(q, bound):
        return spent - np.log(q[pick, outcomes]).sum(axis=1) - potential(future, bound)

    if excess(fast, last).max() <= 0:
        return fast, last, last, 1., float(excess(fast, last).max()), None

    # At fixed temperature, the loss is one common log normaliser plus
    # a maximum of affine functions. SLSQP sees only linear constraints.
    matrix = np.column_stack((design, np.ones(len(design))))

    def decode(z):
        return np.column_stack((z[:-1].reshape(m, 2), np.zeros(m)))

    def objective(z):
        logits = decode(z)
        grad = np.r_[softmax(logits, axis=1)[:, :2].ravel(), 1.]
        return logsumexp(logits, axis=1).sum() + z[-1], grad

    ceiling = max(float(m), last)
    safe = np.einsum("j,ijk->ik", normalise(-history/ceiling), p)
    assert excess(safe, ceiling).max() <= 1e-9
    lower, law = last, None
    q = safe
    for iteration in range(24):
        phi = potential(future, lower)
        rhs = spent - phi
        z = np.log(q[:, :2]/q[:, 2:]).ravel()
        start = np.r_[z, (rhs - design @ z).max()]
        result = minimize(objective, start, jac=True, method="SLSQP",
                          constraints={"type": "ineq", "fun": lambda x: matrix@x-rhs,
                                       "jac": lambda x: matrix},
                          options={"ftol": 1e-13, "maxiter": 300})
        assert result.success, result.message
        q = softmax(decode(result.x), axis=1)
        error = excess(q, lower).max()
        if error <= 1e-11:
            break

        # A joint outcome law supplies a lower bound valid for any announced q.
        # Recompute its true marginals to keep this argument independent of
        # solver equality tolerances.
        res = linprog(phi, A_eq=matrix.T, b_eq=np.r_[q[:, :2].ravel(), 1.], method="highs")
        assert res.success
        pi = np.maximum(res.x, 0)
        pi /= pi.sum()
        marg = (pi @ np.eye(3)[outcomes].reshape(len(pi), -1)).reshape(m, 3)
        gap = spent - xlogy(marg, marg).sum() - pi @ phi
        if gap <= 0:
            break
        derivative = pi @ slope(future, lower)
        assert derivative > 0
        law = {"at": float(lower), "support": np.flatnonzero(pi).tolist(),
               "probability": pi[pi > 0].tolist()}
        lower += gap/derivative
        assert lower <= ceiling+1e-8
        lower = min(lower, ceiling)
    # A feasible upper value uses the actual worst constraint, independently
    # of the dual bound. The two must meet within the declared tolerance.
    t = lower
    if excess(q, t).max() > 0:
        lo, hi = t, min(t+1e-7, ceiling)
        if excess(q, hi).max() > 1e-10:
            raise ArithmeticError(f"Unresolved temperature at {lower} after {iteration+1} solves")
        for _ in range(40):
            mid = (lo+hi)/2
            if excess(q, mid).max() > 0:
                lo = mid
            else:
                hi = mid
        t = hi

    # At the chosen bound, use as much of the fast forecast as possible.
    a, b = 0., 1.
    for _ in range(48):
        c = (a+b)/2
        if excess(q+c*(fast-q), t).max() <= 0:
            a = c
        else:
            b = c
    chosen = q + a*(fast-q)
    return chosen, t, lower, a, float(excess(chosen, t).max()), law


def run(calendar, p, reset):
    k = p.shape[1]
    q = np.empty((len(p), 3))
    log, witnesses = [], {}
    last_year = None
    for date, games in calendar.groupby("date"):
        year = int(games.year.iat[0])
        if last_year is None or (reset and year != last_year):
            history = np.zeros(k)
            spent, t = 0., 1.
        last_year = year
        idx = games.index.to_numpy()
        before = t
        q[idx], t, lower, share, worst, law = decision(p[idx], history, spent, before)
        if law is not None:
            witnesses[date] = law
        y = games.y.to_numpy()
        spent -= np.log(q[idx, y]).sum()
        history -= np.log(p[idx, :, y]).sum(axis=0)
        assert worst <= 1e-9 and spent <= potential(history, t)+1e-9
        assert before <= t <= MAX_GAMES and 0 <= t-lower <= 1.00001e-7
        log.append(dict(date=date, year=year, games=len(games), previous=before, temperature=t,
                        lower=lower, temperature_gap=t-lower, fast_share=share, worst_excess=worst,
                        bound=t*np.log(k), regret=spent-history.min()))
    return q, pd.DataFrame(log), witnesses


def main():
    calendar, _, p = inputs()
    metrics, dates, laws = [], [], {}
    for k in (2, 6):
        for reset in (True, False):
            name = f"{k}_adaptive_" + ("reset" if reset else "carry")
            q, daily, laws[name] = run(calendar, p[:, :k], reset)
            tr = scores(calendar, q, name)
            dates.append(daily.assign(method=name))
            metrics.append(tr)
            print(name, tr.log_loss.mean(), daily.temperature.max(), daily.temperature_gap.max(),
                  daily.groupby("year").temperature.last().to_dict(), flush=True)
    (OUT/"adaptive_witnesses.json").write_text(json.dumps(laws, indent=2)+"\n", encoding="utf-8", newline="\n")
    predictions = pd.concat(metrics, ignore_index=True)
    history = pd.concat(dates, ignore_index=True)
    summary = predictions.groupby("method")[["log_loss", "rps", "brier", "accuracy"]].mean().join(
        history.groupby("method")[["temperature", "bound", "regret", "temperature_gap"]].max())
    for label, frame in [("paths", history), ("predictions", predictions), ("scores", summary.reset_index())]:
        frame.to_csv(OUT/f"adaptive_{label}.csv", index=False, float_format="%.14g", lineterminator="\n")


if __name__ == "__main__":
    main()
