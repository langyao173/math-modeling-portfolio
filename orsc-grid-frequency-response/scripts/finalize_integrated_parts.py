from __future__ import annotations

import argparse

import json
import re
import shutil
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from build_integrated_datasets import (
    PROCESSED,
    process_opsd_external,
    process_power_grid_frequency_database,
    process_rte_frequency,
    process_rte_market,
)
from build_integrated_parts import PartWriter, write_readme, write_sample


PARTS = PROCESSED / "frequency_1min_parts"


def max_existing_part_no() -> int:
    values = []
    for path in PARTS.rglob("*.parquet"):
        match = re.match(r"(\d{4})_", path.name)
        if match:
            values.append(int(match.group(1)))
    return max(values) if values else 0


def remove_remaining_outputs() -> None:
    if not PARTS.exists():
        PARTS.mkdir(parents=True, exist_ok=True)
    for path in PARTS.iterdir():
        if path.is_dir() and (path.name.startswith("osf_pgf_") or path.name == "fr_rte_delta_10s_2015_2019"):
            shutil.rmtree(path)
    for name in [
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
        if path.exists():
            path.unlink()


def scan_parts() -> tuple[pd.DataFrame, pd.DataFrame, int]:
    rows = []
    coverage_rows = []
    total_rows = 0
    for path in sorted(PARTS.rglob("*.parquet")):
        rel = path.relative_to(PROCESSED)
        csv_path = path.with_suffix(".csv.gz")
        table = pq.read_table(path, columns=["timestamp", "source_id", "sample_count"])
        df = table.to_pandas()
        source_id = str(df["source_id"].iloc[0]) if len(df) else path.parent.name
        row_count = len(df)
        sample_count = int(pd.to_numeric(df["sample_count"], errors="coerce").fillna(0).sum()) if len(df) else 0
        start = pd.to_datetime(df["timestamp"], errors="coerce").min() if len(df) else pd.NaT
        end = pd.to_datetime(df["timestamp"], errors="coerce").max() if len(df) else pd.NaT
        match = re.match(r"(\d{4})_", path.name)
        part_no = int(match.group(1)) if match else len(rows) + 1
        total_rows += row_count
        rows.append(
            {
                "part_no": part_no,
                "source_id": source_id,
                "rows": row_count,
                "sample_count": sample_count,
                "start_timestamp": start,
                "end_timestamp": end,
                "parquet_path": str(rel),
                "csv_gz_path": str(csv_path.relative_to(PROCESSED)) if csv_path.exists() else "",
            }
        )
        coverage_rows.append(
            {
                "source_id": source_id,
                "row_count": row_count,
                "source_sample_count": sample_count,
                "start_timestamp": start,
                "end_timestamp": end,
                "part_count": 1,
            }
        )
    part_index = pd.DataFrame(rows).sort_values(["part_no", "source_id"]) if rows else pd.DataFrame()
    coverage_raw = pd.DataFrame(coverage_rows)
    if coverage_raw.empty:
        coverage = coverage_raw
    else:
        coverage = (
            coverage_raw.groupby("source_id", dropna=False)
            .agg(
                row_count=("row_count", "sum"),
                start_timestamp=("start_timestamp", "min"),
                end_timestamp=("end_timestamp", "max"),
                source_sample_count=("source_sample_count", "sum"),
                part_count=("part_count", "sum"),
            )
            .reset_index()
            .sort_values("source_id")
        )
    return part_index, coverage, total_rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archived-scale", action="store_true",
                        help="Recreate the original, incorrect fivefold RTE scale for historical comparison.")
    args = parser.parse_args()
    remove_remaining_outputs()

    writer = PartWriter(PARTS)
    writer.part_no = max_existing_part_no()
    source_records = []
    source_records.extend(process_power_grid_frequency_database(writer))
    source_records.extend(process_rte_frequency(writer, archived_scale=args.archived_scale))

    rte_rows, rte_records = process_rte_market()
    opsd_rows, opsd_records = process_opsd_external()
    source_records.extend(rte_records)
    source_records.extend(opsd_records)

    part_index, coverage, total_rows = scan_parts()
    part_index.to_csv(PROCESSED / "frequency_1min_part_index.csv", index=False)
    coverage.to_csv(PROCESSED / "source_coverage.csv", index=False)

    existing_records = coverage[["source_id", "row_count", "start_timestamp", "end_timestamp", "part_count"]].copy()
    existing_records["record_type"] = "reconstructed_from_parts"
    new_records = pd.DataFrame(source_records)
    if not new_records.empty:
        new_records["record_type"] = "processing_record"
    source_meta = pd.concat([existing_records, new_records], ignore_index=True, sort=False)
    source_meta.to_csv(PROCESSED / "source_metadata.csv", index=False)
    write_sample(part_index)

    report = {
        "frequency_rows": int(total_rows),
        "frequency_parts": int(len(part_index)),
        "coverage_rows": int(len(coverage)),
        "source_record_rows": int(len(source_meta)),
        "rte_market_rows": int(rte_rows),
        "opsd_external_rows": int(opsd_rows),
        "frequency_parts_dir": "data/processed/frequency_1min_parts",
    }
    (PROCESSED / "processing_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_readme(report)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
