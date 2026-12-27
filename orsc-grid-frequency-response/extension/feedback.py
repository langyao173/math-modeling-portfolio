"""Simulated delayed response with a two-step forecast interval and a braking reserve."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from numba import njit

from chronological import K, OUT, PARAMS, ROOT, model, series, windows

RULES = ("none", "plan", "droop", "band", "project", "selective",
         "blend_0", "blend_25", "blend_50", "blend_75")
COLS = ["minutes", "area", "effort", "saturated", "active"]


@njit
def braking_limit(remaining, ramp, maximum, refill=0.):
    # Largest admissible magnitude whose entire ramp back to zero fits.
    # Sum_j max(v-j*r,0) = max_k k*v - k*(k-1)*r/2.
    limit = maximum
    for k in range(1, int(np.ceil(maximum/ramp))+1):
        limit = min(limit, (remaining + (k-1)*refill)/k + (k-1)*ramp/2)
    return max(0., limit)


@njit
def response_interval(y, queued, a, b, theta, left, right, robust):
    if not robust:
        fore = a*a*y + a*b*queued
        lo = (-theta-fore-left)/b
        hi = (theta-fore-right)/b
        if lo > hi:
            lo = hi = .5*(lo+hi)
        return lo, hi
    # For gain g the forecast is a^2 y + g (a queued + u) + disturbance.
    # Intersect the gain-endpoint intervals in the shifted action variable.
    low, high = .5*b, 2*b
    x, z = a*a*y+left, a*a*y+right
    lo = max((-theta-x)/low, (-theta-x)/high)
    hi = min((theta-z)/low, (theta-z)/high)
    if lo > hi:
        # Equalise the two opposing worst residuals.
        lo = hi = -(x+z)/(low+high)
    return lo-a*queued, hi-a*queued


@njit
def simulate(x, plan, bounds, reset, a, theta, gain, method, params,
             hour_budget=0., price=0., adaptive=False, robust=False, use_refill=False,
             aligned=False, beta=0.):
    b, ramp, charge, discharge, emin, emax, eref, eta_c, eta_d = params
    values = np.zeros((len(x), 5))
    state, queued, impact = eref, 0., 0.
    expectation = np.nan
    credit = 0.
    for h in range(len(x)):
        if reset[h]:
            state, queued, impact = eref, 0., 0.
            expectation = np.nan
            credit = 0.
        for m in range(60):
            if hour_budget > 0:
                credit = min(2*hour_budget, credit + hour_budget/60)
            y = x[h, m] + impact
            # Compute the last forecast error from observables only.
            correction = 0. if np.isnan(expectation) else beta*(y-expectation)
            expectation = a*y+b*queued
            # A modest restoring term is shared by all active rules.
            balance = (state-eref)/60
            if method == 0:
                raw = 0.
            elif method == 1:
                raw = balance + plan[h, m]
            elif method == 2:
                raw = balance
                if abs(y) > .45*theta:
                    raw -= .95*y / max(.90*theta, 1.)
            else:
                # u_t first affects y_{t+2}. The previous dose is queued.
                lo, hi = response_interval(y, queued, a, b, theta, bounds[m,0]+correction,
                                           bounds[m,1]+correction, robust)
                prior = balance
                if method == 4 or (method == 5 and not lo <= balance <= hi):
                    prior += plan[h, m]
                if method >= 6:
                    weight = (method-6)*.25
                    pressure = y + (a*b*queued+correction)/(a*a) if aligned else y
                    feedback = -.95*pressure / max(.90*theta, 1.) if abs(pressure) > .45*theta else 0.
                    prior += weight*plan[h, m] + (1-weight)*feedback
                    if price > 0:
                        penalty = price*(1-credit/(2*hour_budget)) if adaptive else price
                        prior = np.sign(prior)*max(0., abs(prior)-penalty)
                raw = min(hi, max(lo, prior))
            room_pos = braking_limit((state-emin)*eta_d, ramp, discharge)
            room_neg = braking_limit((emax-state)/eta_c, ramp, charge)
            lower, upper = max(-room_neg, queued-ramp), min(room_pos, queued+ramp)
            if hour_budget > 0:
                # A known future refill can fund part of the ramp back to zero.
                refill = hour_budget/60 if use_refill else 0.
                room = braking_limit(credit, ramp, max(charge,discharge), refill)
                lower, upper = max(lower,-room), min(upper,room)
            assert lower <= upper + 1e-8
            u = min(upper, max(lower, raw))
            if hour_budget > 0:
                credit -= abs(u)
                assert credit >= -1e-8
            assert abs(u-queued) <= ramp+1e-8
            state += -max(u, 0.)/eta_d + max(-u, 0.)*eta_c
            assert emin-1e-8 <= state <= emax+1e-8
            impact = a*impact + gain*queued
            queued = u
            excess = abs(x[h, m+1]+impact)-theta
            values[h, 0] += excess > 0
            values[h, 1] += max(excess, 0.)
            values[h, 2] += abs(u)
            values[h, 3] += abs(u-raw) > 1e-8
            values[h, 4] += abs(u) > .05
    return values


def prepare(signal, info, tune):
    p = PARAMS
    assert p.delay_min == 1
    params = (p.b_response, p.rmax, p.pmax_ch, p.pmax_dis, p.emin, p.emax, p.eref, p.eta_ch, p.eta_dis)
    start, val, test, end = map(pd.Timestamp, [info.training_from, info.validation_from, info.test_from, info.end])
    if tune:
        # A rolling-origin split within the available history. The original
        # validation month is entirely missing from one series.
        end, test, val = test-pd.Timedelta(hours=1), val-pd.Timedelta(days=30), val-pd.Timedelta(days=30)
    train = signal.reindex(pd.date_range(start, val, freq="min", inclusive="left")).to_numpy()
    ok = np.isfinite(train[1:]) & np.isfinite(train[:-1])
    past, future = train[:-1][ok], train[1:][ok]
    a = float(np.clip((past @ future)/(past @ past), .55, .985))
    theta = float(np.nanquantile(abs(train), .995))
    change = np.quantile(abs(future-past)/60, .995)
    times, lib = windows(signal, start, val-pd.Timedelta(hours=1))
    clock, paths = windows(signal, test, end)
    if not tune and info.training_windows is not None:
        assert len(lib) == info.training_windows
    restart = np.r_[True, np.diff(clock.values) != np.timedelta64(1, "h")]
    days = (clock-test).days
    slots = [np.flatnonzero(times.hour == h) for h in range(24)]
    qp = model.ScenarioMPCSolver(K)
    plans = []
    for time, initial in zip(clock, paths[:, 0]):
        ids = slots[time.hour]
        pick = np.argsort(abs(lib[ids, 0]-initial), kind="stable")[:K]
        sample = lib[ids[pick]]
        plan, _, status = qp.solve(initial+sample-sample[:, :1], np.ones(K)/K, a,
                                   p, theta, change)
        if status != "solved":
            raise RuntimeError((info.source, str(time), status))
        plans.append(plan)
    plans = np.array(plans)
    # Keep the errors for each minute of the hour together. Even the last
    # pair ends strictly before the first validation observation.
    errors = train[2:] - a*a*train[:-2]
    phase = np.arange(len(errors)) % 60
    return paths, plans, restart, a, theta, params, errors, phase, days


def evaluate(signal, info, tune):
    paths, plans, restart, a, theta, params, errors, phase, days = prepare(signal, info, tune)
    tables = []
    cases = [(.05, 14.), (.05, 7.), (.05, 28.)]
    if not tune:
        cases.extend([(.01, 14.), (.10, 14.)])
    for tail, gain in cases:
        bounds = np.array([np.nanquantile(errors[phase == t], [tail, 1-tail]) for t in range(60)])
        for m, rule in enumerate(RULES):
            if tail != .05 and m not in (3, 4, 5):
                continue
            metrics = simulate(paths, plans, bounds, restart, a, theta, gain, m, params)
            df = pd.DataFrame(metrics, columns=COLS).assign(day=days, hours=1, starts=restart.astype(int))
            result = df.groupby("day").sum().reset_index()
            result["source"], result["rule"] = info.source, rule
            result["tail"], result["gain"] = tail, gain
            result["split"] = "validation" if tune else "test"
            tables.append(result)
    return pd.concat(tables, ignore_index=True)


if __name__ == "__main__":
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data/processed"
    metadata = pd.read_csv(OUT / "chronology.csv")
    parts = []
    for info in metadata.itertuples():
        signal = series(folder, info.source)
        for tune in [True, False]:
            parts.append(evaluate(signal, info, tune))
        print(info.source, "done", flush=True)
    days = pd.concat(parts, ignore_index=True)
    totals = days.groupby(["split", "source", "tail", "gain", "rule"], as_index=False)[["hours", "starts"]+COLS].sum()
    for name, table in [("feedback_days", days), ("feedback", totals)]:
        table.to_csv(OUT / f"{name}.csv", index=False, float_format="%.12g", lineterminator="\n")
    from review import select_control
    selected = select_control(totals)
    selected.to_csv(OUT / "policy.csv", index=False, float_format="%.12g", lineterminator="\n")
    print(selected.groupby(["gain", "choice"])[["minutes", "area", "effort"]].sum().round(2).to_string())
