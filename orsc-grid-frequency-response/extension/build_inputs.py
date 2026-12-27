"""Extract only the six observation windows used for continuous control."""
import hashlib
from pathlib import Path
import sys

import pandas as pd

from chronological import ROOT, series
import build_integrated_datasets as data


class MinuteWriter:
    """Keep the original aggregation but skip the auxiliary market and risk tables."""
    def __init__(self, folder, periods):
        self.folder = folder
        self.folder.mkdir(parents=True, exist_ok=True)
        self.periods = periods
        self.parts = []

    def write(self, frame):
        if frame.empty:
            return
        source = frame.source_id.iat[0]
        span = self.periods.loc[source]
        take = frame.timestamp.between(span["first"], span["last"])
        if not take.any():
            return
        columns = ["timestamp", "frequency_deviation_mean_mhz", "cleaning_notes"]
        name = f"{source}_{len(self.parts):03d}.parquet"
        frame.loc[take, columns].to_parquet(self.folder / name, index=False, compression="zstd")
        self.parts.append(dict(source_id=source, parquet_path=name))


def build(raw, folder):
    data.RAW = raw
    periods = pd.read_csv(Path(__file__).with_name("sources.csv"), index_col="source",
                          parse_dates=["first", "last"])
    writer = MinuteWriter(folder, periods)
    data.process_rte_frequency(writer)
    data.process_netztransparenz_recent(writer, start_year=2020)
    data.process_zenodo_cleansed(writer, start_year=2017)
    data.process_fingrid_recent(writer, start_year=2024)
    pd.DataFrame(writer.parts).to_csv(folder / "frequency_1min_part_index.csv", index=False)
    for source, span in periods.iterrows():
        v = series(folder, source)
        times = v.index.to_numpy("datetime64[ns]").astype("<i8")
        digest = hashlib.sha256(times.tobytes() + v.to_numpy("<f8").tobytes()).hexdigest()
        print(source, len(v), digest, flush=True)
        if len(v) != span.observed or digest != span.sha256:
            raise ValueError(f"Minute series differs from the publication snapshot for {source}")


if __name__ == "__main__":
    build(Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else ROOT / "data/raw",
          ROOT / "data/selected")
