"""Causal tail control for the delayed storage simulation.

Only the simulator sees the physical gain and the uncontrolled measurement.
The decision uses the observed deviation, its own commands and fitted tables.
"""
import numpy as np
import pandas as pd
from numba import njit

from feedback import PARAMS, braking_limit, windows

COLS = ("minutes", "area", "effort", "active", "empty", "near_limit",
        "gain_sum", "gain_abs_error", "decisions", "excess_loss", "regret_bound")
P = PARAMS
assert P.delay_min == 1 and P.emax-P.eref == P.eref-P.emin == 10.5
assert P.pmax_dis == P.pmax_ch == 1. and P.eta_dis == P.eta_ch == .94
assert P.rmax == .35 and P.b_response == 14.


def calendar(index):
    return np.asarray(index.hour+24*(index.dayofweek >= 5))


def split(signal, info, tune):
    start, val, test, end = map(pd.Timestamp, [info.training_from, info.validation_from,
                                              info.test_from, info.end])
    if tune:
        val = val-pd.Timedelta(days=30)
        end, test = test-pd.Timedelta(hours=1), val
    train = signal.reindex(pd.date_range(start, val, freq="min", inclusive="left")).to_numpy()
    ok = np.isfinite(train[1:]) & np.isfinite(train[:-1])
    past, future = train[:-1][ok], train[1:][ok]
    a = float(np.clip((past @ future)/(past @ past), .55, .985))
    theta = float(np.nanquantile(abs(train), .995))
    clock, x = windows(signal, test, end)
    reset = np.r_[True, np.diff(clock.values) != np.timedelta64(1, "h")]
    return train, start, (np.ascontiguousarray(x), reset, a, theta), clock, (clock-test).days.to_numpy()


def fit(train, start, theta, clock, use_calendar=True):
    """Minute-specific regressions and signed empirical tail probabilities."""
    windows20 = np.lib.stride_tricks.sliding_window_view(train, 20)
    coef = np.zeros((60, 8, 60))
    tail = np.empty((60, 8, 801))
    grid = np.linspace(-2, 2, 801)*theta
    for m in range(60):
        offset = (m-11) % 60
        x = windows20[offset::60]
        valid = np.isfinite(x).all(1)
        times = pd.date_range(start+pd.Timedelta(minutes=offset+11),
                              periods=len(x), freq="h")[valid]
        slot = calendar(times) if use_calendar else np.zeros(len(times), dtype=int)
        x = x[valid]
        counts = np.bincount(slot, minlength=48)
        sums = np.array([np.bincount(slot, weights=v, minlength=48) for v in x.T]).T
        means = (sums+30*x.mean(0))/(counts[:, None]+30)
        centred = x-means[slot]
        design = centred[:, :12][:, ::-1]
        slopes = np.linalg.solve(design.T @ design, design.T @ centred[:, 12:]).T
        coef[m, :, :12] = slopes
        coef[m, :, 12:] = (means[:, 12:]-means[:, :12][:, ::-1] @ slopes.T).T
        residuals = np.sort(centred[:, 12:]-design @ slopes.T, axis=0)
        for j, errors in enumerate(residuals.T):
            upper = np.searchsorted(errors, theta-grid, side="right")
            lower = np.searchsorted(errors, -theta-grid, side="left")
            tail[m, j] = 1.-(upper+lower)/len(errors)
    return coef, tail, calendar(clock) if use_calendar else np.zeros(len(clock), dtype=int)


@njit
def decision(centre, tail, theta, a, b, prev, recovery, price, scale, steps):
    """Minimise a convex cost over the ramp interval by monotone bisection."""
    lo, hi = max(-1., prev-.35), min(1., prev+.35)
    for _ in range(10):
        v = (lo+hi)*.5
        decay, slope = 1., 0.
        for j in range(1, steps+1):
            f = centre[j]+b*decay*v
            z = min(800., max(0., 400+f*200/theta))
            k = min(799, int(z))
            slope += decay*(tail[j, k]+(z-k)*(tail[j, k+1]-tail[j, k]))
            decay *= a
        target = recovery-np.sign(slope)*max(abs(slope)-price, 0.)*scale
        if v < target:
            lo = v
        else:
            hi = v
    return max(lo, min(hi, target))


@njit(nogil=True)
def simulate(x, reset, a, theta, coef, tail, slot, gains, budget, settings,
             learn=True, cross=True, memory=1., start=0, duration=60):
    """Return hourly outcomes and clock-minute contributions to the totals.

    A unit-gain impulse history separates the observable regressor from the
    realised physical response. Gain updates occur before this minute's choice.
    """
    scale, price, restore, steps, tilt = settings
    outcomes = np.zeros((len(x), 11))
    phase = np.zeros((60, 6))
    past, unit, centre = np.zeros(12), np.zeros(12), np.zeros(8)
    last = 0
    for h in range(len(x)):
        if reset[h]:
            state = prev = impact = credit = impulse = 0.
            n, b = 0, 14.
            mass = crossprod = online = slack = 0.
        for m in range(60):
            credit = min(2*budget, credit+budget/60)
            y = x[h, m]+impact
            if n >= 12 and learn:
                row = coef[(m-1) % 60, 0]
                residual, slope = y-row[12+last], impulse
                for j in range(12):
                    residual -= past[j]*row[j]
                    slope -= unit[j]*row[j]
                loss = (residual-slope*b)**2
                # Store improvement over b=14 to avoid subtracting two large totals.
                online = memory*online+loss-(residual-14.*slope)**2
                prior = memory*(mass+32.)
                slack = memory*slack+loss*slope**2/(prior+slope**2)
                mass = memory*mass+slope*slope
                crossprod = memory*crossprod+residual*slope
                b = max(7., min(28., (14.*32.+crossprod)/(mass+32.)))
            n += 1
            last = slot[h]
            for j in range(11, 0, -1):
                past[j], unit[j] = past[j-1], unit[j-1]
            past[0], unit[0] = y, impulse
            raw = restore*state
            horizon = steps if cross else min(steps, 58-m)
            remaining = duration-(m-start) % 60
            if n >= 12 and horizon > 0 and remaining > 0:
                imp = b*(a*impulse+prev)
                for j in range(1, horizon+1):
                    imp *= a
                    f = imp+coef[m, j, 12+last]
                    for i in range(12):
                        f += coef[m, j, i]*(past[i]-b*unit[i])
                    centre[j] = f-tilt*theta*state/10.5
                fee = price*(1-credit/(2*budget))**2
                raw = decision(centre, tail[m], theta, a, b, prev, raw, fee, scale, horizon)

            pos = braking_limit((state+10.5)*.94, .35, 1.)
            neg = braking_limit((10.5-state)/.94, .35, 1.)
            room = braking_limit(credit, .35, 1.)
            if duration < 60:
                room = min(room, .35*max(0, remaining))
            lo, hi = max(-neg, prev-.35, -room), min(pos, prev+.35, room)
            assert lo <= hi+1e-8
            u = max(lo, min(hi, raw))
            assert remaining > 0 or abs(u) <= 1e-8
            credit -= abs(u)
            state += -max(u, 0.)/.94+max(-u, 0.)*.94
            assert credit >= -1e-8 and abs(state) <= 10.5+1e-8 and abs(u-prev) <= .35+1e-8

            # u first affects the reading two minutes from now.
            gain = gains[h]
            impact, impulse = a*impact+gain*prev, a*impulse+prev
            prev = u
            excess = abs(x[h, m+1]+impact)-theta
            outcomes[h, 0] += excess > 0
            outcomes[h, 1] += max(excess, 0.)
            outcomes[h, 2] += abs(u)
            outcomes[h, 3] += abs(u) > .05
            outcomes[h, 4] += credit < .1
            outcomes[h, 5] += abs(state) > 9.5
            outcomes[h, 6] += b
            outcomes[h, 7] += abs(b-gain)
            outcomes[h, 8] += 1
            phase[(m+1) % 60, 0] += excess > 0
            phase[(m+1) % 60, 1] += max(excess, 0.)
            phase[m, 2] += abs(u)
            native = abs(x[h, m+1]) > theta
            phase[(m+1) % 60, 3] += native
            phase[(m+1) % 60, 4] += native and excess <= 0.
            phase[(m+1) % 60, 5] += (not native) and excess > 0.
        if h+1 == len(x) or reset[h+1]:
            offset = b-14.
            excess_loss = online+2*offset*(crossprod-14.*mass)-(mass+32.)*offset**2
            assert excess_loss <= slack+1e-4
            outcomes[h, 9], outcomes[h, 10] = excess_loss, slack
    return outcomes, phase
