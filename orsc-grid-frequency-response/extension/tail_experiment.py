"""Rolling block selection and ablations of the distributional controller."""
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from feedback import ROOT, OUT, series
from tail_control import COLS, fit, simulate, split

GAIN = (7, 14, 28)
GRID = list(product((10., 30., 60.), (.015, .035, .07), (.004, .006, .009),
                    (2, 3, 4), (0., .07)))
FIELDS = ["scale", "price", "restore", "horizons", "tilt"]
KEYS = ["source", "lag_days"]


def blocks(folder, tune):
    periods = pd.read_csv(OUT/"chronology.csv")
    for info in periods.itertuples():
        signal = series(folder, info.source)
        for lag in (270, 180, 90, 0):
            dates = {name: pd.Timestamp(getattr(info, name))-pd.Timedelta(days=lag)
                     for name in ("training_from", "validation_from", "test_from", "end")}
            shifted = info._replace(**dates, training_windows=None)
            train, start, args, clock, day = split(signal, shifted, tune)
            phase = None if tune else fit(train, start, args[3], clock, False)
            yield info.source, lag, args, fit(train, start, args[3], clock), phase, day


def save(name, frame):
    frame.to_csv(OUT/("tail_"+name+".csv"), index=False, float_format="%.12g", lineterminator="\n")


def calibrate(folder):
    rows = []
    with ThreadPoolExecutor(6) as pool:
        for source, lag, args, estimates, _, days in blocks(folder, True):
            gains = {g: np.full(len(days), float(g)) for g in GAIN}

            def measure(item):
                j, gain = item
                m, _ = simulate(*args, *estimates, gains[gain], 4.5, GRID[j])
                return source, lag, j, gain, len(days), *m.sum(0)[:3]

            rows.extend(pool.map(measure, product(range(len(GRID)), GAIN)))
            print("Calibration", source, lag, flush=True)
    df = pd.DataFrame(rows, columns=KEYS+["setting", "gain", "hours", *COLS[:3]])
    score = df.groupby(KEYS+["setting"], as_index=False).agg(
        worst=("minutes", "max"), total=("minutes", "sum"), effort=("effort", "sum"))
    picked = score.sort_values(KEYS+["worst", "total", "effort", "setting"]).drop_duplicates(KEYS)
    selected = picked.merge(pd.DataFrame(GRID, columns=FIELDS).rename_axis("setting").reset_index(),
                            on="setting", validate="m:1")
    assert len(selected) == 24 and len(df) == 24*len(GRID)*3
    save("calibration", df)
    save("selection", selected)


def evaluate(folder):
    selected = pd.read_csv(OUT/"tail_selection.csv").set_index(KEYS).setting
    results, profiles, by_day = [], [], []
    with ThreadPoolExecutor(6) as pool:
        for source, lag, args, estimates, phase, days in blocks(folder, False):
            setting = int(selected.loc[source, lag])
            parameters = GRID[setting]
            gains = {str(g): np.full(len(days), float(g)) for g in GAIN}
            for start in (7, 28):
                gains[f"start_{start}"] = np.where(days//7 % 2, 35.-start, float(start))
            cases = []
            for name in gains:
                if name.isdigit():
                    cases.extend((name, b, "full") for b in (1.5, 3., 6.))
                    cases.extend((name, 4.5, arm) for arm in
                                 ("one_lead", "phase", "no_cross", "no_tilt", "no_fee"))
                cases.extend((name, 4.5, arm) for arm in ("full", "fixed", "one_week"))

            def run(item):
                mode, budget, rule = item
                scale, price, restore, steps, tilt = parameters
                policy = (scale, 0. if rule == "no_fee" else price, restore,
                          1 if rule == "one_lead" else steps, 0. if rule == "no_tilt" else tilt)
                forecast = phase if rule == "phase" else estimates
                memory = .5**(1./10080) if rule == "one_week" else 1.
                return simulate(*args, *forecast, gains[mode], budget, policy, rule != "fixed",
                                rule != "no_cross", memory)

            for item, (hours, clock) in zip(cases, pool.map(run, cases), strict=True):
                mode, budget, rule = item
                results.append((source, lag, setting, mode, budget, rule, len(days), *hours.sum(0)))
                if mode == "14" and budget == 4.5:
                    for m, v in enumerate(clock):
                        profiles.append((source, lag, rule, m, len(days), *v))
                    if rule == "full":
                        day = pd.DataFrame(hours[:, :9], columns=COLS[:9])
                        day["hours"] = 1
                        by_day.append(day.groupby(days).sum().rename_axis("day").reset_index()
                                      .assign(source=source, lag_days=lag))
            print("Test", source, lag, flush=True)
    ids = ["gain", "budget", "rule"]
    values = ["hours", *COLS]
    frame = pd.DataFrame(results, columns=KEYS+["setting", *ids, *values])
    total = frame.groupby(ids, as_index=False)[values].sum()
    assert len(total) == 39 and total.hours.eq(50166).all()
    clock = pd.DataFrame(profiles, columns=KEYS+["rule", "minute", "hours", *COLS[:3],
                                                "uncontrolled", "prevented", "induced"])
    assert (clock.minutes == clock.uncontrolled+clock.induced-clock.prevented).all()
    save("periods", frame)
    save("summary", total)
    save("clock", clock)
    save("days", pd.concat(by_day))
    print(total[total.budget == 4.5][ids+values[:4]].round(1).to_string(index=False))


if __name__ == "__main__":
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT/"data/selected"
    calibrate(folder)
    evaluate(folder)
