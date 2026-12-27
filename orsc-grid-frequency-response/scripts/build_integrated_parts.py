from __future__ import annotations

import argparse

import json
import re
import shutil
import warnings
from pathlib import Path

import pandas as pd

from build_integrated_datasets import (
    FREQUENCY_COLUMNS,
    PROCESSED,
    normalize_output_frame,
    process_fingrid_recent,
    process_neso_recent,
    process_netztransparenz_recent,
    process_opsd_external,
    process_power_grid_frequency_database,
    process_rte_frequency,
    process_rte_market,
    process_zenodo_cleansed,
    write_schema,
)


warnings.filterwarnings("ignore", category=UserWarning)


def safe_name(value: str) -> str:
    value = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value))
    value = re.sub(r"_+", "_", value).strip("._")
    return value or "part"


class PartWriter:
    def __init__(self, root: Path):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self.part_index: list[dict] = []
        self.coverage_parts: list[pd.DataFrame] = []
        self.part_no = 0
        self.rows = 0

    def write(self, df: pd.DataFrame) -> None:
        if df.empty:
            return
        df = normalize_output_frame(df, FREQUENCY_COLUMNS)
        source_id = str(df["source_id"].iloc[0])
        start = pd.to_datetime(df["timestamp"]).min()
        end = pd.to_datetime(df["timestamp"]).max()
        start_key = start.strftime("%Y%m%d%H%M") if pd.notna(start) else "unknown_start"
        end_key = end.strftime("%Y%m%d%H%M") if pd.notna(end) else "unknown_end"
        self.part_no += 1

        source_dir = self.root / safe_name(source_id)
        source_dir.mkdir(parents=True, exist_ok=True)
        stem = f"{self.part_no:04d}_{safe_name(source_id)}_{start_key}_{end_key}"
        parquet_path = source_dir / f"{stem}.parquet"
        csv_path = source_dir / f"{stem}.csv.gz"
        df.to_parquet(parquet_path, index=False, compression="zstd")
        df.to_csv(csv_path, index=False, compression="gzip")

        row_count = len(df)
        sample_count = int(df["sample_count"].sum()) if "sample_count" in df.columns else row_count
        self.rows += row_count
        self.part_index.append(
            {
                "part_no": self.part_no,
                "source_id": source_id,
                "rows": row_count,
                "sample_count": sample_count,
                "start_timestamp": start,
                "end_timestamp": end,
                "parquet_path": str(parquet_path.relative_to(PROCESSED)),
                "csv_gz_path": str(csv_path.relative_to(PROCESSED)),
            }
        )
        self.coverage_parts.append(
            pd.DataFrame(
                [
                    {
                        "source_id": source_id,
                        "row_count": row_count,
                        "source_sample_count": sample_count,
                        "start_timestamp": start,
                        "end_timestamp": end,
                    }
                ]
            )
        )
        print(f"WROTE {source_id}: {row_count:,} rows -> {parquet_path}", flush=True)

    def close(self) -> None:
        return

    def coverage(self) -> pd.DataFrame:
        if not self.coverage_parts:
            return pd.DataFrame()
        cov = pd.concat(self.coverage_parts, ignore_index=True)
        return (
            cov.groupby("source_id", dropna=False)
            .agg(
                row_count=("row_count", "sum"),
                start_timestamp=("start_timestamp", "min"),
                end_timestamp=("end_timestamp", "max"),
                source_sample_count=("source_sample_count", "sum"),
                part_count=("source_id", "size"),
            )
            .reset_index()
            .sort_values("source_id")
        )

    def index_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.part_index)


def clean_outputs() -> None:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    for name in [
        "frequency_1min_parts",
        "frequency_1min_integrated.parquet",
        "frequency_1min_integrated.csv.gz",
        "opsd_external_1h.parquet",
        "opsd_external_1h.csv.gz",
        "rte_market_30min.parquet",
        "rte_market_30min.csv.gz",
        "source_coverage.csv",
        "source_metadata.csv",
        "frequency_1min_part_index.csv",
        "frequency_1min_sample.csv",
        "processing_report.json",
        "README.md",
    ]:
        path = PROCESSED / name
        if path.is_dir():
            shutil.rmtree(path)
        elif path.exists():
            path.unlink()


def write_sample(part_index: pd.DataFrame, rows: int = 10_000) -> None:
    samples = []
    remaining = rows
    for _, part in part_index.iterrows():
        if remaining <= 0:
            break
        path = PROCESSED / part["parquet_path"]
        df = pd.read_parquet(path)
        take = min(remaining, len(df))
        samples.append(df.head(take))
        remaining -= take
    if samples:
        pd.concat(samples, ignore_index=True).to_csv(PROCESSED / "frequency_1min_sample.csv", index=False)


def write_readme(report: dict) -> None:
    text = f"""# Processed Integrated Datasets

Generated on 2026-06-09.

## Frequency Data

The cleaned frequency dataset is partitioned under:

`frequency_1min_parts/`

Each part is written in both Parquet and compressed CSV format. The index file `frequency_1min_part_index.csv` lists every part, its source, time range, row count, and file paths.

Rows written: {report["frequency_rows"]:,}
Parts written: {report["frequency_parts"]:,}

The schema is documented in `frequency_schema.json`. The grain is one row per source/site per minute, with mean/min/max/std frequency, mHz deviation, within-minute range, and valid source sample count.

## Support Tables

- `opsd_external_1h.parquet` / `.csv.gz`
- `rte_market_30min.parquet` / `.csv.gz`
- `source_coverage.csv`
- `source_metadata.csv`
- `frequency_1min_sample.csv`

## Reproduce

```powershell
python -u scripts/build_integrated_parts.py
```
"""
    (PROCESSED / "README.md").write_text(text, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archived-scale", action="store_true",
                        help="Recreate the original, incorrect fivefold RTE scale for historical comparison.")
    args = parser.parse_args()
    clean_outputs()
    write_schema()
    writer = PartWriter(PROCESSED / "frequency_1min_parts")
    source_records: list[dict] = []

    source_records.extend(process_zenodo_cleansed(writer))
    source_records.extend(process_neso_recent(writer, start_year=2020))
    source_records.extend(process_netztransparenz_recent(writer, start_year=2020))
    source_records.extend(process_fingrid_recent(writer, start_year=2020))
    source_records.extend(process_power_grid_frequency_database(writer))
    source_records.extend(process_rte_frequency(writer, archived_scale=args.archived_scale))

    rte_rows, rte_records = process_rte_market()
    opsd_rows, opsd_records = process_opsd_external()
    source_records.extend(rte_records)
    source_records.extend(opsd_records)

    part_index = writer.index_frame()
    coverage = writer.coverage()
    source_meta = pd.DataFrame(source_records)
    part_index.to_csv(PROCESSED / "frequency_1min_part_index.csv", index=False)
    coverage.to_csv(PROCESSED / "source_coverage.csv", index=False)
    source_meta.to_csv(PROCESSED / "source_metadata.csv", index=False)
    write_sample(part_index)

    report = {
        "frequency_rows": int(writer.rows),
        "frequency_parts": int(len(part_index)),
        "coverage_rows": int(len(coverage)),
        "source_record_rows": int(len(source_meta)),
        "rte_market_rows": int(rte_rows),
        "opsd_external_rows": int(opsd_rows),
        "frequency_parts_dir": "data/processed/frequency_1min_parts",
    }
    (PROCESSED / "processing_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_readme(report)
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
