from __future__ import annotations

import gzip
import io
import json
import math
import re
import shutil
import subprocess
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import h5py
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
CHUNKSIZE = 750_000
NOMINAL_50 = 50.0


def project_rel(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT)).replace("\\", "/")
    except ValueError:
        return str(path).replace("\\", "/")


FREQUENCY_COLUMNS = [
    "timestamp",
    "source_id",
    "provider",
    "country",
    "synchronous_area",
    "measurement_site",
    "nominal_hz",
    "original_resolution",
    "timezone_assumption",
    "frequency_mean_hz",
    "frequency_min_hz",
    "frequency_max_hz",
    "frequency_std_hz",
    "frequency_deviation_mean_mhz",
    "frequency_range_mhz",
    "sample_count",
    "cleaning_notes",
]


@dataclass(frozen=True)
class SourceMeta:
    source_id: str
    provider: str
    country: str
    synchronous_area: str
    measurement_site: str
    nominal_hz: float = NOMINAL_50
    original_resolution: str = "1s"
    timezone_assumption: str = "source_naive"
    cleaning_notes: str = ""


class TableWriter:
    def __init__(self, parquet_path: Path, csv_gz_path: Path, columns: list[str]):
        self.parquet_path = parquet_path
        self.csv_gz_path = csv_gz_path
        self.columns = columns
        self.parquet_writer: pq.ParquetWriter | None = None
        self.csv_handle = gzip.open(csv_gz_path, "wt", encoding="utf-8", newline="")
        self.csv_header_written = False
        self.rows = 0
        self.coverage_parts: list[pd.DataFrame] = []

    def write(self, df: pd.DataFrame) -> None:
        if df.empty:
            return
        df = normalize_output_frame(df, self.columns)
        table = pa.Table.from_pandas(df, preserve_index=False)
        if self.parquet_writer is None:
            self.parquet_writer = pq.ParquetWriter(
                self.parquet_path,
                table.schema,
                compression="zstd",
                use_dictionary=True,
            )
        self.parquet_writer.write_table(table)
        df.to_csv(self.csv_handle, index=False, header=not self.csv_header_written)
        self.csv_header_written = True
        self.rows += len(df)
        if "source_id" in df.columns and "timestamp" in df.columns:
            cov = (
                df.groupby("source_id", dropna=False)
                .agg(
                    row_count=("timestamp", "size"),
                    start_timestamp=("timestamp", "min"),
                    end_timestamp=("timestamp", "max"),
                    sample_count=("sample_count", "sum")
                    if "sample_count" in df.columns
                    else ("timestamp", "size"),
                )
                .reset_index()
            )
            self.coverage_parts.append(cov)

    def close(self) -> None:
        if self.parquet_writer is not None:
            self.parquet_writer.close()
        self.csv_handle.close()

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
                source_sample_count=("sample_count", "sum"),
            )
            .reset_index()
            .sort_values("source_id")
        )


def normalize_output_frame(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    df = df.copy()
    for col in columns:
        if col not in df.columns:
            df[col] = pd.NA
    df = df[columns]
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    for col in [
        "nominal_hz",
        "frequency_mean_hz",
        "frequency_min_hz",
        "frequency_max_hz",
        "frequency_std_hz",
        "frequency_deviation_mean_mhz",
        "frequency_range_mhz",
    ]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
    if "sample_count" in df.columns:
        df["sample_count"] = pd.to_numeric(df["sample_count"], errors="coerce").fillna(0).astype("int64")
    for col in columns:
        if col not in {"timestamp", "sample_count"} and df[col].dtype == "object":
            df[col] = df[col].fillna("").astype(str)
    return df


def ensure_clean_output() -> None:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    generated = [
        "frequency_1min_integrated.parquet",
        "frequency_1min_integrated.csv.gz",
        "opsd_external_1h.parquet",
        "opsd_external_1h.csv.gz",
        "rte_market_30min.parquet",
        "rte_market_30min.csv.gz",
        "source_coverage.csv",
        "source_metadata.csv",
        "frequency_schema.json",
        "processing_report.json",
        "README.md",
    ]
    for name in generated:
        path = PROCESSED / name
        if path.exists():
            path.unlink()


def aggregate_frequency_values(
    timestamps: pd.Series,
    values: pd.Series,
    nominal_hz: float,
    quality: pd.Series | None = None,
    values_are_deviation_mhz: bool = False,
    values_are_deviation_hz: bool = False,
    dayfirst: bool = False,
) -> pd.DataFrame:
    ts = pd.to_datetime(timestamps, errors="coerce", dayfirst=dayfirst)
    vals = pd.to_numeric(values, errors="coerce")
    if values_are_deviation_mhz:
        freq = nominal_hz + vals / 1000.0
    elif values_are_deviation_hz:
        freq = nominal_hz + vals
    else:
        freq = vals

    valid = ts.notna() & freq.notna() & freq.between(nominal_hz - 5.0, nominal_hz + 5.0)
    if quality is not None:
        q = pd.to_numeric(quality, errors="coerce")
        valid &= q.fillna(1).eq(0)
    if not valid.any():
        return pd.DataFrame()

    work = pd.DataFrame(
        {
            "timestamp": ts[valid].dt.floor("min"),
            "frequency_hz": freq[valid].astype("float64"),
        }
    )
    work["freq_sum"] = work["frequency_hz"]
    work["freq_sq_sum"] = work["frequency_hz"] ** 2
    grouped = (
        work.groupby("timestamp", sort=True)
        .agg(
            freq_sum=("freq_sum", "sum"),
            freq_sq_sum=("freq_sq_sum", "sum"),
            frequency_min_hz=("frequency_hz", "min"),
            frequency_max_hz=("frequency_hz", "max"),
            sample_count=("frequency_hz", "size"),
        )
        .reset_index()
    )
    return grouped


def combine_aggregates(parts: list[pd.DataFrame], meta: SourceMeta) -> pd.DataFrame:
    parts = [part for part in parts if not part.empty]
    if not parts:
        return pd.DataFrame(columns=FREQUENCY_COLUMNS)
    df = pd.concat(parts, ignore_index=True)
    grouped = (
        df.groupby("timestamp", sort=True)
        .agg(
            freq_sum=("freq_sum", "sum"),
            freq_sq_sum=("freq_sq_sum", "sum"),
            frequency_min_hz=("frequency_min_hz", "min"),
            frequency_max_hz=("frequency_max_hz", "max"),
            sample_count=("sample_count", "sum"),
        )
        .reset_index()
    )
    grouped["frequency_mean_hz"] = grouped["freq_sum"] / grouped["sample_count"]
    variance = grouped["freq_sq_sum"] / grouped["sample_count"] - grouped["frequency_mean_hz"] ** 2
    grouped["frequency_std_hz"] = np.sqrt(np.maximum(variance, 0.0))
    grouped["frequency_deviation_mean_mhz"] = (grouped["frequency_mean_hz"] - meta.nominal_hz) * 1000.0
    grouped["frequency_range_mhz"] = (grouped["frequency_max_hz"] - grouped["frequency_min_hz"]) * 1000.0
    for key, value in meta.__dict__.items():
        grouped[key] = value
    return grouped[FREQUENCY_COLUMNS]


def parse_year_month(path: Path) -> tuple[int | None, int | None]:
    match = re.search(r"(20\d{2}|19\d{2})[-_]?(\d{1,2})?", path.name)
    if not match:
        return None, None
    year = int(match.group(1))
    month = int(match.group(2)) if match.group(2) else None
    return year, month


def read_csv_chunks(handle, **kwargs) -> Iterable[pd.DataFrame]:
    yield from pd.read_csv(handle, chunksize=CHUNKSIZE, low_memory=False, **kwargs)


def process_zenodo_cleansed(writer: TableWriter, start_year: int = 2012) -> list[dict]:
    print("Processing Zenodo pre-cleaned 1s frequency data...")
    source_map = {
        "Nationalgrid": SourceMeta(
            source_id="gb_nationalgrid_zenodo_2014_2019",
            provider="Zenodo/National Grid",
            country="United Kingdom",
            synchronous_area="Great Britain",
            measurement_site="Nationalgrid",
            original_resolution="1s",
            timezone_assumption="source_naive",
            cleaning_notes="Zenodo Data_cleansed yearly CSV; aggregated to 1 minute.",
        ),
        "TransnetBW": SourceMeta(
            source_id="de_transnetbw_zenodo_2012_2019",
            provider="Zenodo/TransnetBW",
            country="Germany",
            synchronous_area="Continental Europe",
            measurement_site="TransnetBW",
            original_resolution="1s",
            timezone_assumption="source_naive",
            cleaning_notes="Zenodo Data_cleansed yearly CSV; aggregated to 1 minute.",
        ),
        "Fingrid": SourceMeta(
            source_id="fi_fingrid_zenodo_2015_2019",
            provider="Zenodo/Fingrid",
            country="Finland",
            synchronous_area="Nordic",
            measurement_site="Fingrid",
            original_resolution="1s",
            timezone_assumption="source_naive",
            cleaning_notes="Zenodo Data_cleansed yearly CSV; aggregated to 1 minute.",
        ),
    }
    records = []
    outer_path = RAW / "zenodo_preprocessed_frequency" / "Data_cleansed.zip"
    with zipfile.ZipFile(outer_path) as outer:
        for provider, meta in source_map.items():
            members = sorted(
                m
                for m in outer.namelist()
                if m.startswith(f"Data_cleansed/{provider}/") and m.endswith(".zip")
            )
            for member in members:
                year = int(re.search(r"(\d{4})\.zip$", member).group(1))
                if year < start_year:
                    continue
                inner_bytes = outer.read(member)
                with zipfile.ZipFile(io.BytesIO(inner_bytes)) as inner:
                    csv_member = next(m for m in inner.namelist() if m.endswith(".csv"))
                    parts = []
                    with inner.open(csv_member) as handle:
                        for chunk in read_csv_chunks(handle, header=None, names=["timestamp", "frequency_hz"]):
                            parts.append(
                                aggregate_frequency_values(
                                    chunk["timestamp"],
                                    chunk["frequency_hz"],
                                    nominal_hz=meta.nominal_hz,
                                )
                            )
                    out = combine_aggregates(parts, meta)
                    writer.write(out)
                    records.append({"source_id": meta.source_id, "raw_member": member, "year": year, "rows": len(out)})
                    print(f"  {meta.source_id} {year}: {len(out):,} minute rows")
    return records


def process_neso_recent(writer: TableWriter, start_year: int = 2020) -> list[dict]:
    print("Processing NESO recent GB system frequency data...")
    meta = SourceMeta(
        source_id="gb_neso_2020_2026",
        provider="NESO",
        country="United Kingdom",
        synchronous_area="Great Britain",
        measurement_site="GB system frequency",
        original_resolution="1s",
        timezone_assumption="source_naive",
        cleaning_notes="Official NESO monthly resources from 2020 onward; aggregated to 1 minute.",
    )
    records = []
    for path in sorted((RAW / "neso_system_frequency").glob("*")):
        year, _ = parse_year_month(path)
        if year is None or year < start_year:
            continue
        parts = []
        if path.suffix.lower() == ".zip":
            with zipfile.ZipFile(path) as z:
                csv_member = next(m for m in z.namelist() if m.lower().endswith(".csv"))
                with z.open(csv_member) as handle:
                    for chunk in read_csv_chunks(handle):
                        parts.append(
                            aggregate_frequency_values(
                                chunk["dtm"],
                                chunk["f"],
                                nominal_hz=meta.nominal_hz,
                                dayfirst=True,
                            )
                        )
        else:
            for chunk in read_csv_chunks(path):
                parts.append(
                    aggregate_frequency_values(
                        chunk["dtm"],
                        chunk["f"],
                        nominal_hz=meta.nominal_hz,
                        dayfirst=True,
                    )
                )
        out = combine_aggregates(parts, meta)
        writer.write(out)
        records.append({"source_id": meta.source_id, "raw_file": project_rel(path), "rows": len(out)})
        print(f"  NESO {path.name}: {len(out):,} minute rows")
    return records


def process_netztransparenz_recent(writer: TableWriter, start_year: int = 2020) -> list[dict]:
    print("Processing Netztransparenz recent Continental Europe frequency data...")
    meta = SourceMeta(
        source_id="de_netztransparenz_2020_2022",
        provider="Netztransparenz",
        country="Germany",
        synchronous_area="Continental Europe",
        measurement_site="Continental Europe frequency",
        original_resolution="1s",
        timezone_assumption="Europe/Berlin source time",
        cleaning_notes="Official nested monthly CSV archives from 2020 onward; aggregated to 1 minute.",
    )
    records = []
    for outer_path in sorted((RAW / "netztransparenz_frequency").glob("*_frequenz.zip")):
        year = int(outer_path.name[:4])
        if year < start_year:
            continue
        with zipfile.ZipFile(outer_path) as outer:
            for inner_info in sorted(outer.infolist(), key=lambda i: i.filename):
                if not inner_info.filename.lower().endswith(".zip"):
                    continue
                inner_bytes = outer.read(inner_info)
                with zipfile.ZipFile(io.BytesIO(inner_bytes)) as inner:
                    csv_member = next(m for m in inner.namelist() if m.lower().endswith(".csv"))
                    parts = []
                    with inner.open(csv_member) as handle:
                        for chunk in read_csv_chunks(
                            handle,
                            header=None,
                            names=["date", "time", "series", "frequency_hz"],
                        ):
                            ts = chunk["date"].astype(str) + " " + chunk["time"].astype(str)
                            parts.append(
                                aggregate_frequency_values(
                                    ts,
                                    chunk["frequency_hz"],
                                    nominal_hz=meta.nominal_hz,
                                )
                            )
                    out = combine_aggregates(parts, meta)
                    writer.write(out)
                    records.append({"source_id": meta.source_id, "raw_member": inner_info.filename, "rows": len(out)})
                    print(f"  Netztransparenz {inner_info.filename}: {len(out):,} minute rows")
    return records


def list_tar_members(path: Path) -> list[str]:
    proc = subprocess.run(
        ["tar", "-tf", str(path)],
        cwd=ROOT,
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    return [line.strip() for line in proc.stdout.splitlines() if line.strip() and line.lower().endswith(".csv")]


def extract_tar_member(path: Path, member: str) -> bytes:
    proc = subprocess.run(
        ["tar", "-xOf", str(path), member],
        cwd=ROOT,
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    return proc.stdout


def process_fingrid_recent(writer: TableWriter, start_year: int = 2020) -> list[dict]:
    print("Processing Fingrid recent Nordic 10 Hz frequency data...")
    meta = SourceMeta(
        source_id="fi_fingrid_2020_2026",
        provider="Fingrid",
        country="Finland",
        synchronous_area="Nordic",
        measurement_site="Fingrid 400 kV substations",
        original_resolution="10Hz",
        timezone_assumption="Europe/Helsinki source time",
        cleaning_notes="Official daily 10 Hz CSV files inside monthly ZIP/7z archives; valid values aggregated to 1 minute.",
    )
    records = []
    for path in sorted((RAW / "fingrid_frequency").glob("*")):
        year, _ = parse_year_month(path)
        if year is None or year < start_year:
            continue
        monthly_parts = []
        if path.suffix.lower() == ".zip":
            with zipfile.ZipFile(path) as z:
                members = sorted(m for m in z.namelist() if m.lower().endswith(".csv"))
                for member in members:
                    with z.open(member) as handle:
                        day_parts = []
                        for chunk in read_csv_chunks(handle):
                            day_parts.append(
                                aggregate_frequency_values(
                                    chunk["Time"],
                                    chunk["Value"],
                                    nominal_hz=meta.nominal_hz,
                                )
                            )
                        monthly_parts.extend(day_parts)
        elif path.suffix.lower() == ".7z":
            for member in list_tar_members(path):
                data = extract_tar_member(path, member)
                day_parts = []
                for chunk in read_csv_chunks(io.BytesIO(data)):
                    day_parts.append(
                        aggregate_frequency_values(
                            chunk["Time"],
                            chunk["Value"],
                            nominal_hz=meta.nominal_hz,
                        )
                    )
                monthly_parts.extend(day_parts)
        else:
            continue
        out = combine_aggregates(monthly_parts, meta)
        writer.write(out)
        records.append({"source_id": meta.source_id, "raw_file": project_rel(path), "rows": len(out)})
        print(f"  Fingrid {path.name}: {len(out):,} minute rows")
    return records


SITE_COUNTRY = {
    "DE": "Germany",
    "UK": "United Kingdom",
    "FR": "France",
    "ES": "Spain",
    "PT": "Portugal",
    "TR": "Turkey",
    "IS": "Iceland",
    "FO": "Faroe Islands",
    "EE": "Estonia",
    "SE": "Sweden",
    "US": "United States",
    "ZA": "South Africa",
    "RU": "Russia",
    "HR": "Croatia",
    "PL": "Poland",
}


def synchronous_area_for_site(site_code: str, nominal_hz: float) -> str:
    if site_code.startswith("US"):
        if "TX" in site_code:
            return "Texas Interconnection"
        return "US Interconnection"
    if site_code.startswith("IS"):
        return "Icelandic Grid"
    if site_code.startswith("FO"):
        return "Faroe Grid"
    if site_code.startswith("SE"):
        return "Nordic"
    if site_code.startswith("UK"):
        return "Great Britain"
    if site_code.startswith("EE"):
        return "Baltic Grid"
    if site_code.startswith("ZA"):
        return "South African Grid"
    if site_code.startswith("RU"):
        return "Russian Grid"
    if site_code.startswith("ES_GC"):
        return "Gran Canaria"
    if site_code.startswith("ES_PM"):
        return "Mallorca"
    if nominal_hz == 60:
        return "60 Hz grid"
    return "Continental Europe"


def process_power_grid_frequency_database(writer: TableWriter) -> list[dict]:
    print("Processing Power Grid Frequency Database OSF records...")
    records = []
    for path in sorted((RAW / "power_grid_frequency_database").glob("*")):
        if not path.is_file():
            continue
        header = pd.read_csv(path, sep=";", nrows=0, compression=None).columns.tolist()
        frequency_cols = [c for c in header if re.match(r"^f(50|60)_", c)]
        if not frequency_cols:
            continue
        for freq_col in frequency_cols:
            prefix, site_code = freq_col.split("_", 1)
            nominal = float(prefix[1:])
            quality_col = f"QI_{site_code}"
            country_prefix = site_code.split("_")[0]
            meta = SourceMeta(
                source_id=f"osf_pgf_{site_code.lower()}",
                provider="Power Grid Frequency Database / OSF",
                country=SITE_COUNTRY.get(country_prefix, country_prefix),
                synchronous_area=synchronous_area_for_site(site_code, nominal),
                measurement_site=site_code,
                nominal_hz=nominal,
                original_resolution="1s",
                timezone_assumption="source_naive",
                cleaning_notes="OSF semicolon CSV; f50/f60 columns interpreted as mHz deviation; QI==0 rows retained; aggregated to 1 minute.",
            )
            parts = []
            usecols = ["Time", freq_col]
            if quality_col in header:
                usecols.append(quality_col)
            for chunk in read_csv_chunks(path, sep=";", usecols=usecols, compression=None):
                quality = chunk[quality_col] if quality_col in chunk.columns else None
                parts.append(
                    aggregate_frequency_values(
                        chunk["Time"],
                        chunk[freq_col],
                        nominal_hz=nominal,
                        quality=quality,
                        values_are_deviation_mhz=True,
                    )
                )
            out = combine_aggregates(parts, meta)
            writer.write(out)
            records.append({"source_id": meta.source_id, "raw_file": project_rel(path), "rows": len(out)})
            print(f"  OSF {path.name} {site_code}: {len(out):,} minute rows")
    return records


def process_rte_frequency(writer: TableWriter, *, archived_scale: bool = False) -> list[dict]:
    # Zenodo 10887024, build_delta_10s/Frequency.py: delta = (f - 50 Hz) / 0.2 Hz.
    # The campaign's historical scale is retained solely to reproduce its tables.
    scale = 1.0 if archived_scale else 0.2
    print("Processing RTE 10-second frequency deviation data...")
    meta = SourceMeta(
        source_id="fr_rte_delta_10s_2015_2019",
        provider="RTE / Zenodo storage dataset",
        country="France",
        synchronous_area="Continental Europe",
        measurement_site="RTE frequency deviation",
        nominal_hz=NOMINAL_50,
        original_resolution="10s",
        timezone_assumption="UTC-like pandas epoch timestamps",
        cleaning_notes=("Historical scale error: delta_10s.h5 treated as Hz" if archived_scale else
                        "delta_10s.h5 multiplied by 0.2 Hz before minute aggregation"),
    )
    path = RAW / "rte_frequency_storage" / "delta_10s.h5"
    parts = []
    with h5py.File(path, "r") as f:
        axis = f["df/axis1"]
        values = f["df/block0_values"]
        total = axis.shape[0]
        step = 1_500_000
        for start in range(0, total, step):
            stop = min(start + step, total)
            timestamps = pd.to_datetime(axis[start:stop], unit="ns")
            vals = pd.Series(values[start:stop, 0] * scale)
            parts.append(
                aggregate_frequency_values(
                    pd.Series(timestamps),
                    vals,
                    nominal_hz=meta.nominal_hz,
                    values_are_deviation_hz=True,
                )
            )
    out = combine_aggregates(parts, meta)
    writer.write(out)
    print(f"  RTE delta_10s: {len(out):,} minute rows")
    return [{"source_id": meta.source_id, "raw_file": project_rel(path), "rows": len(out)}]


def h5_dataframe(path: Path) -> pd.DataFrame:
    with h5py.File(path, "r") as f:
        columns = [c.decode("utf-8") if isinstance(c, bytes) else str(c) for c in f["df/axis0"][:]]
        timestamps = pd.to_datetime(f["df/axis1"][:], unit="ns")
        values = f["df/block0_values"][:]
    df = pd.DataFrame(values, columns=columns)
    df.insert(0, "timestamp", timestamps)
    return df


def process_rte_market() -> tuple[int, list[dict]]:
    print("Processing RTE market/storage support data...")
    frames = []
    for filename in ["pa.h5", "pd.h5", "pb.h5"]:
        df = h5_dataframe(RAW / "rte_frequency_storage" / filename)
        value_cols = [c for c in df.columns if c != "timestamp"]
        df = df.rename(columns={c: f"{filename[:-3]}_{c}" for c in value_cols})
        frames.append(df)
    out = frames[0]
    for frame in frames[1:]:
        out = out.merge(frame, on="timestamp", how="outer")
    out = out.sort_values("timestamp")
    out.insert(1, "provider", "RTE / Zenodo storage dataset")
    out.insert(2, "country", "France")
    parquet_path = PROCESSED / "rte_market_30min.parquet"
    csv_path = PROCESSED / "rte_market_30min.csv.gz"
    out.to_parquet(parquet_path, index=False, compression="zstd")
    out.to_csv(csv_path, index=False, compression="gzip")
    print(f"  RTE market rows: {len(out):,}")
    return len(out), [{"source_id": "rte_market_30min", "rows": len(out)}]


def process_opsd_external() -> tuple[int, list[dict]]:
    print("Processing OPSD hourly external variables...")
    zip_path = RAW / "opsd_time_series" / "opsd-time_series-2020-10-06.zip"
    member = "opsd-time_series-2020-10-06/time_series_60min_singleindex.csv"
    with zipfile.ZipFile(zip_path) as z:
        with z.open(member) as handle:
            df = pd.read_csv(handle, low_memory=False)
    df = df.rename(columns={"utc_timestamp": "timestamp_utc"})
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], errors="coerce", utc=True)
    df["cet_cest_timestamp"] = df["cet_cest_timestamp"].astype("string")
    df = df.sort_values("timestamp_utc")
    parquet_path = PROCESSED / "opsd_external_1h.parquet"
    csv_path = PROCESSED / "opsd_external_1h.csv.gz"
    df.to_parquet(parquet_path, index=False, compression="zstd")
    df.to_csv(csv_path, index=False, compression="gzip")
    print(f"  OPSD hourly rows: {len(df):,}; columns: {len(df.columns):,}")
    return len(df), [{"source_id": "opsd_external_1h", "rows": len(df), "columns": len(df.columns)}]


def write_schema() -> None:
    schema = {
        "frequency_1min_integrated": {
            "grain": "one row per source/site per minute",
            "columns": {
                "timestamp": "Source timestamp floored to minute. Timezone handling is documented in timezone_assumption.",
                "source_id": "Stable integrated source identifier.",
                "provider": "Original data provider or packaging source.",
                "country": "Country or territory of measurement/provider.",
                "synchronous_area": "Power-grid synchronous area where known.",
                "measurement_site": "System/site label.",
                "nominal_hz": "Nominal system frequency, usually 50 Hz.",
                "original_resolution": "Raw sampling resolution before aggregation.",
                "timezone_assumption": "Timezone interpretation used during cleaning.",
                "frequency_mean_hz": "Mean frequency within the minute.",
                "frequency_min_hz": "Minimum valid frequency within the minute.",
                "frequency_max_hz": "Maximum valid frequency within the minute.",
                "frequency_std_hz": "Within-minute standard deviation.",
                "frequency_deviation_mean_mhz": "Mean deviation from nominal frequency in mHz.",
                "frequency_range_mhz": "Within-minute max-min range in mHz.",
                "sample_count": "Number of valid raw samples retained in the minute.",
                "cleaning_notes": "Source-specific cleaning and conversion notes.",
            },
        }
    }
    (PROCESSED / "frequency_schema.json").write_text(json.dumps(schema, indent=2), encoding="utf-8")


def write_readme(report: dict) -> None:
    readme = f"""# Processed Integrated Datasets

Generated on 2026-06-09.

## Main Outputs

- `frequency_1min_integrated.parquet`
- `frequency_1min_integrated.csv.gz`
- `opsd_external_1h.parquet`
- `opsd_external_1h.csv.gz`
- `rte_market_30min.parquet`
- `rte_market_30min.csv.gz`
- `source_coverage.csv`
- `source_metadata.csv`
- `frequency_schema.json`
- `processing_report.json`

## Frequency Table

The main frequency table is a cleaned long table at one-minute grain. Raw 1-second and 10 Hz files were not concatenated directly because that would create a very large, hard-to-use table. Instead, each source/site/minute contains mean, min, max, standard deviation, range, deviation from nominal frequency, and retained sample count.

Rows written: {report.get("frequency_rows", 0):,}

Historical duplicated data are deduplicated by using Zenodo's `Data_cleansed` files for 2012-2019 where available, and official raw provider files for newer periods. OSF standalone research recordings and RTE 10-second France deviations are included as separate source/site rows.

## Reproduce

```powershell
python scripts/build_integrated_datasets.py
```
"""
    (PROCESSED / "README.md").write_text(readme, encoding="utf-8")


def main() -> int:
    ensure_clean_output()
    write_schema()
    frequency_writer = TableWriter(
        PROCESSED / "frequency_1min_integrated.parquet",
        PROCESSED / "frequency_1min_integrated.csv.gz",
        FREQUENCY_COLUMNS,
    )
    source_records: list[dict] = []
    try:
        source_records.extend(process_zenodo_cleansed(frequency_writer))
        source_records.extend(process_neso_recent(frequency_writer, start_year=2020))
        source_records.extend(process_netztransparenz_recent(frequency_writer, start_year=2020))
        source_records.extend(process_fingrid_recent(frequency_writer, start_year=2020))
        source_records.extend(process_power_grid_frequency_database(frequency_writer))
        source_records.extend(process_rte_frequency(frequency_writer))
    finally:
        frequency_writer.close()

    rte_rows, rte_records = process_rte_market()
    opsd_rows, opsd_records = process_opsd_external()
    source_records.extend(rte_records)
    source_records.extend(opsd_records)

    coverage = frequency_writer.coverage()
    coverage.to_csv(PROCESSED / "source_coverage.csv", index=False)
    source_meta = pd.DataFrame(source_records)
    source_meta.to_csv(PROCESSED / "source_metadata.csv", index=False)
    report = {
        "frequency_rows": frequency_writer.rows,
        "rte_market_rows": rte_rows,
        "opsd_external_rows": opsd_rows,
        "frequency_parquet": "data/processed/frequency_1min_integrated.parquet",
        "frequency_csv_gz": "data/processed/frequency_1min_integrated.csv.gz",
        "coverage_rows": len(coverage),
        "source_record_rows": len(source_meta),
    }
    (PROCESSED / "processing_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_readme(report)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
