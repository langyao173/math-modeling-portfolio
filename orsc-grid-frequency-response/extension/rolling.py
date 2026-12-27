"""Apply the same control selection to three earlier, disjoint test quarters."""
from pathlib import Path
import sys

import pandas as pd

from feedback import COLS, OUT, ROOT, evaluate, series
from review import select_control


def run(folder):
    metadata = pd.read_csv(OUT / "chronology.csv")
    tables = []
    for info in metadata.itertuples():
        signal = series(folder, info.source)
        for lag in (90, 180, 270):
            dates = {name: pd.Timestamp(getattr(info, name))-pd.Timedelta(days=lag)
                     for name in ["training_from", "validation_from", "test_from", "end"]}
            assert dates["training_from"] >= signal.index.min()
            shifted = info._replace(**dates, training_windows=None)
            for tune in (True, False):
                daily = evaluate(signal, shifted, tune)
                part = daily[daily["tail"] == .05]
                result = part.groupby(["split", "source", "tail", "gain", "rule"], as_index=False)[
                    ["hours", "starts"]+COLS].sum()
                result["lag_days"] = lag
                result["test_start"] = dates["test_from"]
                result["test_end"] = dates["end"]
                tables.append(result)
            print(info.source, lag, "days earlier", flush=True)
    totals = pd.concat(tables, ignore_index=True)
    selected = pd.concat([select_control(part) for _, part in totals.groupby("lag_days")], ignore_index=True)
    for name, frame in [("rolling", totals), ("rolling_choices", selected)]:
        frame.to_csv(OUT / (name + ".csv"), index=False, float_format="%.12g", lineterminator="\n")
    print(selected.groupby(["gain", "choice"])[["hours", "minutes", "effort"]].sum().round(2).to_string())


if __name__ == "__main__":
    run(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data/processed")
