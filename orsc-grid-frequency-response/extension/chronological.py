"""Conditional one-hour simulations on consecutive hours, without selecting future peaks."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from review import summarize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import problem3_frequency_response_optimization as model

OUT = ROOT / "results/extension"
PARAMS = model.StorageParams()
K = 30
SCALES = (0., .25, .5, .75, 1.)


def series(folder, source):
    index = pd.read_csv(folder / "frequency_1min_part_index.csv")
    files = index.loc[index.source_id == source, "parquet_path"]
    columns = ["timestamp", "frequency_deviation_mean_mhz"]
    if source == "fr_rte_delta_10s_2015_2019":
        info = pd.read_parquet(folder / files.item().replace("\\", "/"), columns=["cleaning_notes"])
        if not info.cleaning_notes.iloc[0].startswith("delta_10s.h5 multiplied by 0.2 Hz"):
            raise ValueError("Rebuild the RTE series on the corrected 0.2 Hz scale before running this experiment.")
    pieces = [pd.read_parquet(folder / name.replace("\\", "/"), columns=columns) for name in files]
    df = pd.concat(pieces, ignore_index=True)
    df.timestamp = pd.to_datetime(df.timestamp)
    return df.dropna().groupby("timestamp").frequency_deviation_mean_mhz.mean().sort_index()


def windows(values, start, end):
    # A window includes one observation at decision time and sixty outcomes.
    # Only the outcomes enter the loss. Missing minutes invalidate a whole hour.
    times = pd.date_range(start, end, freq="h", inclusive="left")
    z = values.reindex(pd.date_range(start, end, freq="min")).to_numpy(dtype=float)
    matrix = np.lib.stride_tricks.sliding_window_view(z, 61)[::60]
    ok = np.isfinite(matrix).all(axis=1)
    return times[ok], matrix[ok]


def measure(x, u, threshold):
    loss = np.abs(x[1:]) - threshold
    return int((loss > 0).sum()), np.maximum(loss, 0).sum(), np.abs(u).sum()


def evaluate_source(folder, source):
    signal = series(folder, source)
    end = signal.index.max().floor("h")
    test = end - pd.Timedelta(days=90)
    val = test - pd.Timedelta(days=30)
    start = val - pd.Timedelta(days=365)
    # The last training window must finish strictly before validation starts.
    past = signal.reindex(pd.date_range(start, val, freq="min", inclusive="left"))
    x = past.to_numpy()
    valid = np.isfinite(x[1:]) & np.isfinite(x[:-1])
    prev, nxt = x[:-1][valid], x[1:][valid]
    ar = float(np.clip((prev @ nxt) / (prev @ prev), .55, .985))
    limit = float(np.nanquantile(np.abs(x), .995))
    change = np.quantile(np.abs(nxt - prev) / 60, .995)
    assert limit > 0 and change > 0
    times, library = windows(signal, start, val - pd.Timedelta(hours=1))
    assert times[-1] + pd.Timedelta(hours=1) < val
    slots = [np.flatnonzero(times.hour == hour) for hour in range(24)]
    assert min(map(len, slots)) >= K
    solver = model.ScenarioMPCSolver(K)
    rows = []
    for split, first, last in [("validation", val, test - pd.Timedelta(hours=1)), ("test", test, end)]:
        clock, actual = windows(signal, first, last)
        for time, path in zip(clock, actual):
            ids = slots[time.hour]
            distance = np.abs(library[ids, 0] - path[0])
            nearest = ids[np.argsort(distance, kind="stable")[:K]]
            sample = library[nearest]
            # The only target-window inputs at this point are its hour and x[0].
            scenarios = path[0] + sample - sample[:, :1]
            plan, _, status = solver.solve(scenarios, np.ones(K)/K, ar, PARAMS, limit, change)
            if status != "solved":
                raise RuntimeError((source, str(time), status))
            scores = []
            for gain in SCALES:
                controlled, effort, energy, _ = model.apply_sequence(path, gain * plan, ar, PARAMS)
                assert energy.min() >= PARAMS.emin - 1e-7 and energy.max() <= PARAMS.emax + 1e-7
                scores.append((f"gain_{gain:g}", controlled, effort))
            controlled, effort, _ = model.simulate_feedback(path, ar, PARAMS, .45*limit, "Deadband droop")
            scores.append(("droop", controlled, effort))
            for rule, controlled, effort in scores:
                minutes, area, energy = measure(controlled, effort, limit)
                rows.append((source, split, (time-first).days, time.hour, rule, minutes, area, energy))
    meta = dict(source=source, training_from=str(start), validation_from=str(val), test_from=str(test),
                end=str(end), training_windows=len(library), valid_train_minutes=past.count(),
                ar1=ar, q995_mhz=limit, change_q995=change)
    data = pd.DataFrame(rows, columns=["source", "split", "day", "hour", "rule", "minutes", "area", "energy"])
    return data, meta


def aggregate(raw):
    # Preserve paired hours within a source and choose a scale on validation
    # only. A tie favours less total effort and then a smaller numerical gain.
    keys = ["source", "split", "day", "hour"]
    assert raw.groupby(keys).size().eq(6).all()
    assert not raw.duplicated(keys+["rule"]).any()
    daily = raw.groupby(["source", "split", "day", "rule"], as_index=False).agg(
        hours=("hour", "size"), minutes=("minutes", "sum"), area=("area", "sum"), energy=("energy", "sum"))
    return summarize(daily), daily


if __name__ == "__main__":
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data/processed"
    parts, metadata = [], []
    for source in sorted(model.SOURCE_LABELS):
        data, info = evaluate_source(folder, source)
        print(source, len(data)//6, "complete windows", flush=True)
        parts.append(data)
        metadata.append(info)
    results, daily = aggregate(pd.concat(parts, ignore_index=True))
    OUT.mkdir(parents=True, exist_ok=True)
    for name, df in [("chronology", pd.DataFrame(metadata)), ("daily", daily), ("chronological", results)]:
        df.to_csv(OUT / (name + ".csv"), index=False, float_format="%.13g", lineterminator="\n")
    print(results.to_string(index=False))
