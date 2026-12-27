from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from scipy import signal, stats


ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
PARTS = PROCESSED / "frequency_1min_parts"
OUT = ROOT / "results" / "problem1"
TABLES = OUT / "tables"
FIGURES = OUT / "figures"
EVENTS = OUT / "events"

RISK_WINDOWS_MIN = 60
TRAIN_FRACTION = 0.70
EVENT_MERGE_GAP_MIN = 2
EVENT_PRE_MIN = 15
EVENT_POST_MIN = 30
RISK_CAP = 3.0
RNG = np.random.default_rng(20250611)
AUDIT_CUTOFF_TIMESTAMP = pd.Timestamp("2026-06-11 23:59:59")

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

REPRESENTATIVE_SOURCE_ORDER = [
    "gb_nationalgrid_zenodo_2014_2019",
    "de_transnetbw_zenodo_2012_2019",
    "fi_fingrid_zenodo_2015_2019",
    "fr_rte_delta_10s_2015_2019",
    "gb_neso_2020_2026",
    "de_netztransparenz_2020_2022",
    "fi_fingrid_2020_2026",
]

SOURCE_LABELS = {
    "gb_nationalgrid_zenodo_2014_2019": "GB",
    "gb_neso_2020_2026": "GB-NESO",
    "de_transnetbw_zenodo_2012_2019": "CE-DE",
    "de_netztransparenz_2020_2022": "CE-DE-2020",
    "fi_fingrid_zenodo_2015_2019": "Nordic-FI",
    "fi_fingrid_2020_2026": "Nordic-FI-2020",
    "fr_rte_delta_10s_2015_2019": "CE-FR",
}

PALETTE = [
    "#0072B2",  # blue
    "#D55E00",  # vermillion
    "#009E73",  # green
    "#CC79A7",  # reddish purple
    "#F0E442",  # yellow
    "#56B4E9",  # sky blue
    "#E69F00",  # orange
    "#000000",
]


@dataclass
class SourceResult:
    source_id: str
    frame: pd.DataFrame
    thresholds: dict
    profile: dict
    events: list[dict]
    boundary: list[dict]
    audit: dict
    whiteness: dict


def configure_matplotlib() -> None:
    candidates = [
        "Microsoft YaHei",
        "SimHei",
        "Noto Sans CJK SC",
        "Source Han Sans SC",
        "Arial Unicode MS",
        "DejaVu Sans",
    ]
    installed = {font.name for font in font_manager.fontManager.ttflist}
    chosen = next((name for name in candidates if name in installed), "DejaVu Sans")
    plt.rcParams.update(
        {
            "font.sans-serif": [chosen],
            "axes.unicode_minus": False,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "axes.edgecolor": "#333333",
            "axes.labelcolor": "#222222",
            "xtick.color": "#333333",
            "ytick.color": "#333333",
            "grid.color": "#DDDDDD",
            "grid.linewidth": 0.6,
        }
    )


def ensure_dirs() -> None:
    for path in [TABLES, FIGURES, EVENTS]:
        path.mkdir(parents=True, exist_ok=True)


def read_part_index(limit_sources: list[str] | None = None) -> pd.DataFrame:
    index = pd.read_csv(PROCESSED / "frequency_1min_part_index.csv")
    if limit_sources:
        index = index[index["source_id"].isin(limit_sources)].copy()
    index["parquet_path"] = index["parquet_path"].map(lambda value: PROCESSED / str(value))
    return index.sort_values(["source_id", "start_timestamp", "part_no"])


def read_source_frame(part_index: pd.DataFrame, source_id: str) -> tuple[pd.DataFrame, dict]:
    paths = part_index.loc[part_index["source_id"] == source_id, "parquet_path"].tolist()
    frames = [pd.read_parquet(path, columns=FREQUENCY_COLUMNS) for path in paths]
    df = pd.concat(frames, ignore_index=True)
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["timestamp", "frequency_deviation_mean_mhz"])
    df = df.sort_values("timestamp")
    raw_rows = int(len(df))
    duplicate_rows = int(df["timestamp"].duplicated(keep=False).sum())
    future_rows = int((df["timestamp"] > AUDIT_CUTOFF_TIMESTAMP).sum())

    if df["timestamp"].duplicated().any():
        meta_cols = [
            "source_id",
            "provider",
            "country",
            "synchronous_area",
            "measurement_site",
            "nominal_hz",
            "original_resolution",
            "timezone_assumption",
            "cleaning_notes",
        ]
        agg = {
            "frequency_mean_hz": "mean",
            "frequency_min_hz": "min",
            "frequency_max_hz": "max",
            "frequency_std_hz": "mean",
            "frequency_deviation_mean_mhz": "mean",
            "frequency_range_mhz": "max",
            "sample_count": "sum",
        }
        for col in meta_cols:
            agg[col] = "first"
        df = df.groupby("timestamp", as_index=False, sort=True).agg(agg)

    df = df.reset_index(drop=True)
    dedup_rows = int(len(df))
    audit = {
        "source_id": source_id,
        "raw_rows": raw_rows,
        "deduplicated_rows": dedup_rows,
        "duplicate_timestamp_rows": duplicate_rows,
        "duplicate_rows_removed": raw_rows - dedup_rows,
        "duplicate_removed_ratio": float((raw_rows - dedup_rows) / max(raw_rows, 1)),
        "future_timestamp_rows": future_rows,
        "start_timestamp": str(df["timestamp"].min()),
        "end_timestamp": str(df["timestamp"].max()),
        "audit_cutoff_timestamp": str(AUDIT_CUTOFF_TIMESTAMP),
        "timestamp_audit_status": "future_timestamp" if future_rows > 0 else "ok",
    }
    return df, audit


def expected_samples_per_minute(resolution: str | float | int) -> float:
    text = str(resolution).lower()
    if "10hz" in text or "10 hz" in text:
        return 600.0
    if "1s" in text or "1 sec" in text:
        return 60.0
    if "10s" in text or "10 sec" in text:
        return 6.0
    return np.nan


def quantiles(values: pd.Series, probs: list[float]) -> dict[str, float]:
    clean = values.replace([np.inf, -np.inf], np.nan).dropna()
    if clean.empty:
        return {f"q{int(p * 1000):04d}": np.nan for p in probs}
    return {f"q{int(p * 1000):04d}": float(clean.quantile(p)) for p in probs}


def engineer_features(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    df = df.copy()
    df["x_mhz"] = df["frequency_deviation_mean_mhz"].astype(float)
    df["abs_x_mhz"] = df["x_mhz"].abs()
    df["dt_seconds"] = df["timestamp"].diff().dt.total_seconds()
    valid_gap = df["dt_seconds"].between(30, 90)
    df["rocof_mhz_per_s"] = np.where(valid_gap, df["x_mhz"].diff() / df["dt_seconds"], np.nan)
    df["abs_rocof_mhz_per_s"] = np.abs(df["rocof_mhz_per_s"])
    df["rolling_std_60min_mhz"] = (
        df["x_mhz"].rolling(RISK_WINDOWS_MIN, min_periods=15).std().astype(float)
    )
    df["range_mhz"] = df["frequency_range_mhz"].astype(float).clip(lower=0)
    resolution = df["original_resolution"].dropna().iloc[0] if df["original_resolution"].notna().any() else ""
    expected = expected_samples_per_minute(resolution)
    if math.isfinite(expected):
        df["low_sample_flag"] = df["sample_count"].astype(float) < 0.8 * expected
    else:
        df["low_sample_flag"] = False

    split_idx = max(1, int(len(df) * TRAIN_FRACTION))
    train = df.iloc[:split_idx]
    thresholds = {
        "source_id": str(df["source_id"].iloc[0]),
        "train_start": str(train["timestamp"].min()),
        "train_end": str(train["timestamp"].max()),
        "train_rows": int(len(train)),
    }
    for prefix, col in [
        ("abs_x_mhz", "abs_x_mhz"),
        ("abs_rocof_mhz_per_s", "abs_rocof_mhz_per_s"),
        ("rolling_std_60min_mhz", "rolling_std_60min_mhz"),
        ("range_mhz", "range_mhz"),
    ]:
        for key, value in quantiles(train[col], [0.95, 0.99, 0.995, 0.999]).items():
            thresholds[f"{prefix}_{key}"] = value

    x99 = max(thresholds["abs_x_mhz_q0990"], 1e-9)
    r99 = max(thresholds["abs_rocof_mhz_per_s_q0990"], 1e-12)
    std99 = max(thresholds["rolling_std_60min_mhz_q0990"], 1e-9)
    range99 = max(thresholds["range_mhz_q0990"], 1e-9)
    df["z_x"] = (df["abs_x_mhz"] / x99).clip(upper=RISK_CAP)
    df["z_rocof"] = (df["abs_rocof_mhz_per_s"] / r99).clip(upper=RISK_CAP).fillna(0)
    df["z_volatility"] = (df["rolling_std_60min_mhz"] / std99).clip(upper=RISK_CAP).fillna(0)
    df["z_range"] = (df["range_mhz"] / range99).clip(upper=RISK_CAP).fillna(0)
    exceed99 = (df["abs_x_mhz"] > x99).astype(float)
    df["z_duration"] = exceed99.rolling(RISK_WINDOWS_MIN, min_periods=1).mean()
    df["risk_index"] = (
        df[["z_x", "z_rocof", "z_volatility", "z_range", "z_duration"]].sum(axis=1) / 5.0
    )
    for key, value in quantiles(train.assign(risk_index=df.loc[train.index, "risk_index"])["risk_index"], [0.95, 0.99, 0.995, 0.999]).items():
        thresholds[f"risk_index_{key}"] = value

    minute_of_day = df["timestamp"].dt.hour * 60 + df["timestamp"].dt.minute
    df["hour"] = df["timestamp"].dt.hour
    df["minute"] = df["timestamp"].dt.minute
    df["minute_of_day"] = minute_of_day
    for period in [15, 30, 60]:
        distance = np.minimum(minute_of_day % period, period - (minute_of_day % period))
        df[f"boundary_{period}min"] = distance <= 1
    return df, thresholds


def summarize_source(df: pd.DataFrame, thresholds: dict) -> dict:
    days = max((df["timestamp"].max() - df["timestamp"].min()).total_seconds() / 86400.0, 1e-9)
    x = df["x_mhz"].dropna()
    abs_x = df["abs_x_mhz"].dropna()
    risk = df["risk_index"].dropna()
    return {
        "source_id": str(df["source_id"].iloc[0]),
        "provider": str(df["provider"].iloc[0]),
        "country": str(df["country"].iloc[0]),
        "synchronous_area": str(df["synchronous_area"].iloc[0]),
        "measurement_site": str(df["measurement_site"].iloc[0]),
        "original_resolution": str(df["original_resolution"].iloc[0]),
        "start_timestamp": str(df["timestamp"].min()),
        "end_timestamp": str(df["timestamp"].max()),
        "rows": int(len(df)),
        "coverage_days": float(days),
        "mean_x_mhz": float(x.mean()),
        "std_x_mhz": float(x.std()),
        "mad_x_mhz": float((x - x.median()).abs().median()),
        "skew_x": float(stats.skew(x, nan_policy="omit")) if len(x) > 2 else np.nan,
        "kurtosis_pearson_x": float(stats.kurtosis(x, fisher=False, nan_policy="omit")) if len(x) > 3 else np.nan,
        "q95_abs_x_mhz": float(abs_x.quantile(0.95)),
        "q99_abs_x_mhz": float(abs_x.quantile(0.99)),
        "q995_abs_x_mhz": float(abs_x.quantile(0.995)),
        "q999_abs_x_mhz": float(abs_x.quantile(0.999)),
        "rms_rocof_mhz_per_s": float(np.sqrt(np.nanmean(np.square(df["rocof_mhz_per_s"])))),
        "q99_abs_rocof_mhz_per_s": float(df["abs_rocof_mhz_per_s"].quantile(0.99)),
        "mean_range_mhz": float(df["range_mhz"].mean()),
        "q99_range_mhz": float(df["range_mhz"].quantile(0.99)),
        "mean_risk_index": float(risk.mean()),
        "q999_risk_index": float(risk.quantile(0.999)),
        "theta_x99_train_mhz": thresholds["abs_x_mhz_q0990"],
        "theta_rocof99_train_mhz_per_s": thresholds["abs_rocof_mhz_per_s_q0990"],
    }


def update_sequence_audit(df: pd.DataFrame, audit: dict) -> dict:
    valid_gap = df["dt_seconds"].between(30, 90)
    positive_gap = df["dt_seconds"].dropna()
    audit = dict(audit)
    audit.update(
        {
            "valid_30_90s_gap_ratio": float(valid_gap.mean()),
            "large_gap_count": int((positive_gap > 90).sum()),
            "nonpositive_gap_count": int((positive_gap <= 0).sum()),
            "low_sample_row_ratio": float(df["low_sample_flag"].mean()),
            "audit_status": "excluded_future_timestamp"
            if audit["timestamp_audit_status"] != "ok"
            else "ok",
        }
    )
    return audit


def autocorrelation_at_lags(values: np.ndarray, lags: list[int]) -> dict[str, float]:
    values = values[np.isfinite(values)]
    if len(values) < max(lags) + 2:
        return {f"acf_lag_{lag}": np.nan for lag in lags}
    values = values - np.nanmean(values)
    out = {}
    for lag in lags:
        left = values[:-lag]
        right = values[lag:]
        denom = np.sqrt(np.sum(left**2) * np.sum(right**2))
        out[f"acf_lag_{lag}"] = float(np.sum(left * right) / denom) if denom > 0 else np.nan
    return out


def whiteness_diagnostics(df: pd.DataFrame, max_lag: int = 60) -> dict:
    x = df["x_mhz"].replace([np.inf, -np.inf], np.nan).dropna().to_numpy(dtype=float)
    if len(x) > 200_000:
        start = max(0, (len(x) - 200_000) // 2)
        x_test = x[start : start + 200_000]
    else:
        x_test = x
    lags = [1, 5, 15, 30, 60]
    result = {
        "source_id": str(df["source_id"].iloc[0]),
        "n_used": int(len(x_test)),
        "max_lag": max_lag,
    }
    result.update(autocorrelation_at_lags(x_test, lags))
    if len(x_test) < max_lag + 2:
        result.update({"ljung_box_q": np.nan, "ljung_box_p": np.nan})
        return result
    rho = []
    centered = x_test - np.nanmean(x_test)
    for lag in range(1, max_lag + 1):
        left = centered[:-lag]
        right = centered[lag:]
        denom = np.sqrt(np.sum(left**2) * np.sum(right**2))
        rho.append(float(np.sum(left * right) / denom) if denom > 0 else 0.0)
    n = len(centered)
    q_stat = n * (n + 2) * sum((rho_k**2) / max(n - k, 1) for k, rho_k in enumerate(rho, start=1))
    result.update(
        {
            "ljung_box_q": float(q_stat),
            "ljung_box_p": float(stats.chi2.sf(q_stat, max_lag)),
        }
    )
    return result


def risk_ratio_ci(exposed_events: int, exposed_total: int, base_events: int, base_total: int) -> tuple[float, float, float]:
    a = exposed_events + 0.5
    b = exposed_total + 1.0
    c = base_events + 0.5
    d = base_total + 1.0
    rr = (a / b) / (c / d)
    se = math.sqrt(max(1.0 / a - 1.0 / b + 1.0 / c - 1.0 / d, 0.0))
    lo = math.exp(math.log(rr) - 1.96 * se)
    hi = math.exp(math.log(rr) + 1.96 * se)
    return float(rr), float(lo), float(hi)


def boundary_effects(df: pd.DataFrame, thresholds: dict) -> list[dict]:
    rows = []
    metrics = [
        ("abs_x_mhz", thresholds["abs_x_mhz_q0990"], "频率偏差"),
        ("abs_rocof_mhz_per_s", thresholds["abs_rocof_mhz_per_s_q0990"], "分钟变化率"),
        ("risk_index", thresholds["risk_index_q0990"], "综合风险"),
    ]
    for period in [15, 30, 60]:
        boundary = df[f"boundary_{period}min"]
        for col, threshold, metric_name in metrics:
            valid = df[col].replace([np.inf, -np.inf], np.nan).notna()
            b = boundary & valid
            nb = (~boundary) & valid
            exceed = df[col] > threshold
            rr, lo, hi = risk_ratio_ci(int((exceed & b).sum()), int(b.sum()), int((exceed & nb).sum()), int(nb.sum()))
            sample_b = df.loc[b, col].dropna()
            sample_nb = df.loc[nb, col].dropna()
            if len(sample_b) > 50_000:
                sample_b = sample_b.sample(50_000, random_state=20250611)
            if len(sample_nb) > 50_000:
                sample_nb = sample_nb.sample(50_000, random_state=20250612)
            p_value = np.nan
            if len(sample_b) > 20 and len(sample_nb) > 20:
                p_value = float(stats.mannwhitneyu(sample_b, sample_nb, alternative="two-sided").pvalue)
            rows.append(
                {
                    "source_id": str(df["source_id"].iloc[0]),
                    "boundary_period_min": period,
                    "metric": metric_name,
                    "threshold": float(threshold),
                    "risk_prob_boundary": float((exceed & b).sum() / max(b.sum(), 1)),
                    "risk_prob_nonboundary": float((exceed & nb).sum() / max(nb.sum(), 1)),
                    "risk_ratio": rr,
                    "risk_ratio_ci95_low": lo,
                    "risk_ratio_ci95_high": hi,
                    "mean_boundary": float(df.loc[b, col].mean()),
                    "mean_nonboundary": float(df.loc[nb, col].mean()),
                    "mann_whitney_p": p_value,
                }
            )
    return rows


def classify_event(peak: pd.Series, boundary_flag: bool, quality_ratio: float, ri99: float) -> str:
    if quality_ratio > 0.10:
        return "疑似数据质量事件"
    if boundary_flag and peak["risk_index"] > ri99:
        return "交易/调度边界事件"
    components = {
        "大偏差事件": peak["z_x"],
        "高变化率事件": peak["z_rocof"],
        "持续偏离事件": peak["z_duration"],
        "高波动事件": peak["z_volatility"],
        "分钟极差事件": peak["z_range"],
    }
    return max(components, key=components.get)


def extract_events(df: pd.DataFrame, thresholds: dict) -> list[dict]:
    candidate = (
        (df["risk_index"] > thresholds["risk_index_q0995"])
        | (df["abs_x_mhz"] > thresholds["abs_x_mhz_q0995"])
        | (df["abs_rocof_mhz_per_s"] > thresholds["abs_rocof_mhz_per_s_q0995"])
    )
    idx = np.flatnonzero(candidate.to_numpy())
    if len(idx) == 0:
        return []
    groups: list[tuple[int, int]] = []
    start = prev = int(idx[0])
    for cur in idx[1:]:
        gap = (df.loc[int(cur), "timestamp"] - df.loc[prev, "timestamp"]).total_seconds() / 60.0
        if gap <= EVENT_MERGE_GAP_MIN:
            prev = int(cur)
        else:
            groups.append((start, prev))
            start = prev = int(cur)
    groups.append((start, prev))

    events = []
    source_id = str(df["source_id"].iloc[0])
    theta_x = thresholds["abs_x_mhz_q0990"]
    for event_no, (lo, hi) in enumerate(groups, start=1):
        block = df.iloc[lo : hi + 1]
        peak_idx = int(block["risk_index"].idxmax())
        peak = df.loc[peak_idx]
        boundary_flag = bool(block[["boundary_15min", "boundary_30min", "boundary_60min"]].any().any())
        quality_ratio = float(block["low_sample_flag"].mean())
        duration_min = (block["timestamp"].max() - block["timestamp"].min()).total_seconds() / 60.0 + 1.0
        exceed_area = float(np.maximum(block["abs_x_mhz"] - theta_x, 0).sum())
        events.append(
            {
                "event_id": f"{source_id}_E{event_no:05d}",
                "source_id": source_id,
                "synchronous_area": str(block["synchronous_area"].iloc[0]),
                "country": str(block["country"].iloc[0]),
                "start_timestamp": str(block["timestamp"].min()),
                "end_timestamp": str(block["timestamp"].max()),
                "duration_min": float(duration_min),
                "pre_window_start": str(block["timestamp"].min() - pd.Timedelta(minutes=EVENT_PRE_MIN)),
                "post_window_end": str(block["timestamp"].max() + pd.Timedelta(minutes=EVENT_POST_MIN)),
                "max_abs_deviation_mhz": float(block["abs_x_mhz"].max()),
                "nadir_deviation_mhz": float(block["x_mhz"].min()),
                "max_rocof_mhz_per_s": float(block["abs_rocof_mhz_per_s"].max()),
                "exceedance_area_mhz_min": exceed_area,
                "max_risk_index": float(block["risk_index"].max()),
                "boundary_flag": int(boundary_flag),
                "quality_issue_ratio": quality_ratio,
                "event_type": classify_event(peak, boundary_flag, quality_ratio, thresholds["risk_index_q0990"]),
                "peak_timestamp": str(peak["timestamp"]),
            }
        )
    return events


def process_source(part_index: pd.DataFrame, source_id: str) -> SourceResult:
    df, audit = read_source_frame(part_index, source_id)
    df, thresholds = engineer_features(df)
    audit = update_sequence_audit(df, audit)
    whiteness = whiteness_diagnostics(df)
    boundary = boundary_effects(df, thresholds)
    events = extract_events(df, thresholds)
    profile = summarize_source(df, thresholds)
    return SourceResult(source_id, df, thresholds, profile, events, boundary, audit, whiteness)


def select_representatives(source_ids: list[str], max_sources: int = 4) -> list[str]:
    selected = [src for src in REPRESENTATIVE_SOURCE_ORDER if src in source_ids]
    return selected[:max_sources] if selected else source_ids[:max_sources]


def empirical_ccdf(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    values = np.sort(values[np.isfinite(values)])
    if len(values) == 0:
        return values, values
    y = 1.0 - np.arange(1, len(values) + 1) / len(values)
    return values, np.maximum(y, 1.0 / len(values))


def plot_ccdf(samples: dict[str, np.ndarray]) -> None:
    if not samples:
        return
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    for i, (source_id, values) in enumerate(samples.items()):
        x, y = empirical_ccdf(values)
        ax.semilogy(x, y, color=PALETTE[i % len(PALETTE)], lw=2, label=SOURCE_LABELS.get(source_id, source_id))
    z = np.linspace(0, 8, 400)
    ax.semilogy(z, 2 * stats.norm.sf(z), "--", color="#555555", lw=1.6, label="正态基准")
    ax.set_xlim(0, 8)
    ax.set_ylim(1e-5, 1)
    ax.set_xlabel("标准化绝对频率偏差 |x| / σ")
    ax.set_ylabel("尾部概率 P(|x|/σ > z)")
    ax.set_title("频率偏差经验尾部分布与正态基准")
    ax.grid(True, which="both", alpha=0.6)
    ax.legend(frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig01_deviation_ccdf.png")
    plt.close(fig)


def plot_heatmap(heat_rows: list[pd.DataFrame]) -> None:
    if not heat_rows:
        return
    heat = pd.concat(heat_rows, ignore_index=True)
    grid = heat.groupby(["hour", "minute"], as_index=False)["risk_index"].mean()
    matrix = grid.pivot(index="hour", columns="minute", values="risk_index").sort_index()
    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    image = ax.imshow(matrix.values, aspect="auto", cmap="viridis", origin="lower")
    ax.set_xlabel("分钟")
    ax.set_ylabel("小时")
    ax.set_title("跨源平均日内综合风险热力图")
    ax.set_xticks(np.arange(0, 60, 10))
    ax.set_yticks(np.arange(0, 24, 3))
    cbar = fig.colorbar(image, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label("平均 RI")
    fig.tight_layout()
    fig.savefig(FIGURES / "fig02_daily_risk_heatmap.png")
    plt.close(fig)


def plot_boundary(boundary_df: pd.DataFrame, reps: list[str]) -> None:
    data = boundary_df[
        boundary_df["source_id"].isin(reps)
        & (boundary_df["metric"].isin(["频率偏差", "分钟变化率", "综合风险"]))
    ].copy()
    if data.empty:
        return
    data["label"] = data["source_id"].map(lambda src: SOURCE_LABELS.get(src, src))
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.8), sharey=True)
    for ax, period in zip(axes, [15, 30, 60]):
        subset = data[data["boundary_period_min"] == period]
        labels = sorted(subset["label"].unique())
        x = np.arange(len(labels))
        width = 0.23
        for offset, metric in zip([-width, 0, width], ["频率偏差", "分钟变化率", "综合风险"]):
            vals = [
                subset[(subset["label"] == label) & (subset["metric"] == metric)]["risk_ratio"].mean()
                for label in labels
            ]
            ax.bar(x + offset, vals, width=width, label=metric)
        ax.axhline(1.0, color="#333333", lw=1, ls="--")
        ax.set_title(f"{period}分钟边界")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=25, ha="right")
        ax.grid(True, axis="y", alpha=0.5)
    axes[0].set_ylabel("风险放大系数")
    axes[-1].legend(frameon=False, loc="upper left", bbox_to_anchor=(1.02, 1.0))
    fig.suptitle("交易/调度边界窗口风险放大")
    fig.tight_layout()
    fig.savefig(FIGURES / "fig03_boundary_effects.png")
    plt.close(fig)


def plot_ranking(ranking: pd.DataFrame) -> None:
    plot_data = ranking[ranking["analysis_tier"] == "core_long_series"].copy()
    if plot_data.empty:
        plot_data = ranking.copy()
    top = plot_data.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.0, 5.2))
    colors = [PALETTE[i % len(PALETTE)] for i in range(len(top))]
    labels = [SOURCE_LABELS.get(src, src) for src in top["source_id"]]
    ax.barh(labels, top["risk_score"], color=colors)
    ax.set_xlabel("综合风险排序分数")
    ax.set_title("核心长序列跨区域频率风险排序")
    ax.grid(True, axis="x", alpha=0.5)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig04_region_risk_ranking.png")
    plt.close(fig)


def plot_psd(psd_rows: list[pd.DataFrame]) -> None:
    if not psd_rows:
        return
    fig, ax = plt.subplots(figsize=(7.4, 4.8))
    for i, psd in enumerate(psd_rows):
        label = SOURCE_LABELS.get(str(psd["source_id"].iloc[0]), str(psd["source_id"].iloc[0]))
        ax.plot(psd["cycles_per_day"], psd["power_norm"], lw=1.8, color=PALETTE[i], label=label)
    marks = [
        (1440, "24h", 0.85, 0.5),
        (720, "12h", 0.76, 0.8),
        (60, "1h", 0.90, 0.4),
        (30, "30min", 0.82, 0.4),
        (15, "15min", 0.90, 0.4),
    ]
    for period_min, label, y_text, x_offset in marks:
        x_mark = 1440 / period_min
        ax.axvline(x_mark, color="#888888", lw=0.9, ls="--")
        ax.text(x_mark + x_offset, y_text, label, va="center", ha="left", fontsize=8, color="#555555")
    ax.set_xlim(0, 120)
    ax.set_ylim(0, 1.08)
    ax.set_xlabel("频率（cycles/day）")
    ax.set_ylabel("归一化功率谱")
    ax.set_title("分钟频率偏差的周期结构")
    ax.grid(True, alpha=0.5)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig05_psd_periodicity.png")
    plt.close(fig)


def plot_event_gallery(event_df: pd.DataFrame, frames: dict[str, pd.DataFrame]) -> None:
    if event_df.empty or not frames:
        return
    top = event_df.sort_values("max_risk_index", ascending=False).head(12)
    fig, axes = plt.subplots(2, 1, figsize=(8.4, 6.2), sharex=True)
    source_color = {source_id: PALETTE[i % len(PALETTE)] for i, source_id in enumerate(frames)}
    for _, event in top.iterrows():
        df = frames[event["source_id"]]
        peak = pd.to_datetime(event["peak_timestamp"])
        lo = peak - pd.Timedelta(minutes=EVENT_PRE_MIN)
        hi = peak + pd.Timedelta(minutes=EVENT_POST_MIN)
        block = df[(df["timestamp"] >= lo) & (df["timestamp"] <= hi)].copy()
        block["relative_min"] = (block["timestamp"] - peak).dt.total_seconds() / 60.0
        label = SOURCE_LABELS.get(event["source_id"], event["source_id"])
        color = source_color[event["source_id"]]
        axes[0].plot(block["relative_min"], block["x_mhz"], alpha=0.55, lw=1.2, color=color, label=label)
        axes[1].plot(block["relative_min"], block["risk_index"], alpha=0.55, lw=1.2, color=color)
    axes[0].axvline(0, color="#333333", ls="--", lw=1)
    axes[1].axvline(0, color="#333333", ls="--", lw=1)
    axes[0].set_ylabel("偏差 x (mHz)")
    axes[1].set_ylabel("RI")
    axes[1].set_xlabel("相对事件峰值时间（分钟）")
    axes[0].set_title("极端事件峰值对齐轨迹")
    axes[0].grid(True, alpha=0.45)
    axes[1].grid(True, alpha=0.45)
    handles, labels = axes[0].get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    axes[0].legend(by_label.values(), by_label.keys(), frameon=False, ncol=3)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig06_event_gallery.png")
    plt.close(fig)


def build_psd_frame(df: pd.DataFrame) -> pd.DataFrame:
    x = df["x_mhz"].replace([np.inf, -np.inf], np.nan).dropna().to_numpy(dtype=float)
    if len(x) > 200_000:
        x = x[:200_000]
    x = x - np.nanmean(x)
    if len(x) < 4096:
        return pd.DataFrame()
    freqs, power = signal.welch(x, fs=1.0, nperseg=min(8192, len(x)))
    cycles_per_day = freqs * 1440.0
    mask = (cycles_per_day > 0) & (cycles_per_day <= 120)
    power = power[mask]
    return pd.DataFrame(
        {
            "source_id": str(df["source_id"].iloc[0]),
            "cycles_per_day": cycles_per_day[mask],
            "power_norm": power / max(np.nanmax(power), 1e-12),
        }
    )


def rank_sources(
    profile_df: pd.DataFrame,
    event_df: pd.DataFrame,
    boundary_df: pd.DataFrame,
    audit_df: pd.DataFrame,
) -> pd.DataFrame:
    event_summary = (
        event_df.groupby("source_id", as_index=False)
        .agg(event_count=("event_id", "count"), event_intensity=("max_risk_index", "mean"))
        if not event_df.empty
        else pd.DataFrame(columns=["source_id", "event_count", "event_intensity"])
    )
    boundary_summary = (
        boundary_df[boundary_df["metric"] == "综合风险"]
        .groupby("source_id", as_index=False)["risk_ratio"]
        .mean()
        .rename(columns={"risk_ratio": "boundary_sensitivity"})
    )
    audit_cols = [
        "source_id",
        "audit_status",
        "timestamp_audit_status",
        "future_timestamp_rows",
        "duplicate_rows_removed",
        "duplicate_removed_ratio",
    ]
    ranking = (
        profile_df.merge(event_summary, on="source_id", how="left")
        .merge(boundary_summary, on="source_id", how="left")
        .merge(audit_df[audit_cols], on="source_id", how="left")
    )
    ranking[["event_count", "event_intensity", "boundary_sensitivity"]] = ranking[
        ["event_count", "event_intensity", "boundary_sensitivity"]
    ].fillna(0)
    ranking["analysis_tier"] = np.select(
        [
            ranking["audit_status"].ne("ok"),
            (ranking["coverage_days"] >= 365.0) & (ranking["rows"] >= 100_000),
        ],
        ["audit_excluded", "core_long_series"],
        default="short_site_series",
    )
    ranking["events_per_day"] = ranking["event_count"] / ranking["coverage_days"].clip(lower=1e-9)
    for col in ["mean_risk_index", "q999_risk_index", "event_intensity", "boundary_sensitivity"]:
        ranking[f"{col}_rank_score"] = ranking[col].rank(pct=True)
    ranking["risk_score"] = ranking[
        [
            "mean_risk_index_rank_score",
            "q999_risk_index_rank_score",
            "event_intensity_rank_score",
            "boundary_sensitivity_rank_score",
        ]
    ].mean(axis=1)
    return ranking.sort_values("risk_score", ascending=False)


def select_core_scenarios(event_df: pd.DataFrame, ranking_df: pd.DataFrame) -> pd.DataFrame:
    if event_df.empty:
        return event_df.copy()
    eligible_sources = ranking_df.loc[ranking_df["analysis_tier"] == "core_long_series", "source_id"]
    scenarios = event_df[
        event_df["source_id"].isin(eligible_sources)
        & (event_df["quality_issue_ratio"] <= 0.10)
        & (event_df["max_risk_index"].notna())
    ].copy()
    if scenarios.empty:
        return scenarios
    scenarios["source_type_rank"] = scenarios.groupby(["source_id", "event_type"])["max_risk_index"].rank(
        method="first",
        ascending=False,
    )
    balanced = scenarios[scenarios["source_type_rank"] <= 20]
    severe = scenarios.nlargest(300, "max_risk_index")
    out = (
        pd.concat([balanced, severe], ignore_index=True)
        .drop_duplicates("event_id")
        .sort_values("max_risk_index", ascending=False)
        .head(600)
    )
    return out.drop(columns=["source_type_rank"], errors="ignore")


def write_outputs(results: list[SourceResult], representatives: list[str]) -> None:
    profile_df = pd.DataFrame([result.profile for result in results])
    threshold_df = pd.DataFrame([result.thresholds for result in results])
    audit_df = pd.DataFrame([result.audit for result in results])
    whiteness_df = pd.DataFrame([result.whiteness for result in results])
    boundary_df = pd.DataFrame([row for result in results for row in result.boundary])
    event_df = pd.DataFrame([row for result in results for row in result.events])
    ranking_df = rank_sources(profile_df, event_df, boundary_df, audit_df)
    scenario_df = select_core_scenarios(event_df, ranking_df)

    coverage_cols = [
        "source_id",
        "provider",
        "country",
        "synchronous_area",
        "measurement_site",
        "original_resolution",
        "start_timestamp",
        "end_timestamp",
        "rows",
        "coverage_days",
    ]
    coverage_df = profile_df[coverage_cols].merge(
        audit_df[
            [
                "source_id",
                "audit_status",
                "duplicate_rows_removed",
                "future_timestamp_rows",
                "valid_30_90s_gap_ratio",
                "low_sample_row_ratio",
            ]
        ],
        on="source_id",
        how="left",
    )
    coverage_df.to_csv(TABLES / "coverage_table.csv", index=False, encoding="utf-8-sig")
    audit_df.to_csv(TABLES / "data_quality_audit.csv", index=False, encoding="utf-8-sig")
    profile_df.to_csv(TABLES / "frequency_deviation_statistics.csv", index=False, encoding="utf-8-sig")
    threshold_df.to_csv(TABLES / "thresholds_by_source.csv", index=False, encoding="utf-8-sig")
    whiteness_df.to_csv(TABLES / "whiteness_diagnostics.csv", index=False, encoding="utf-8-sig")
    boundary_df.to_csv(TABLES / "boundary_effects.csv", index=False, encoding="utf-8-sig")
    ranking_df.to_csv(TABLES / "regional_risk_ranking.csv", index=False, encoding="utf-8-sig")
    event_df.to_csv(EVENTS / "extreme_event_library.csv", index=False, encoding="utf-8-sig")
    scenario_df.to_csv(EVENTS / "core_event_scenarios.csv", index=False, encoding="utf-8-sig")

    sample_frames = {}
    ccdf_samples: dict[str, np.ndarray] = {}
    heat_rows = []
    psd_rows = []
    for result in results:
        df = result.frame
        if result.source_id in representatives:
            sample_frames[result.source_id] = df
            values = (df["abs_x_mhz"] / max(df["x_mhz"].std(), 1e-9)).dropna().to_numpy()
            if len(values) > 120_000:
                values = RNG.choice(values, size=120_000, replace=False)
            ccdf_samples[result.source_id] = values
            psd = build_psd_frame(df)
            if not psd.empty:
                psd_rows.append(psd)
        if result.audit["audit_status"] == "ok":
            heat_rows.append(df.groupby(["hour", "minute"], as_index=False)["risk_index"].mean())

    plot_ccdf(ccdf_samples)
    plot_heatmap(heat_rows)
    plot_boundary(boundary_df, representatives)
    plot_ranking(ranking_df)
    plot_psd(psd_rows[:4])
    if not event_df.empty:
        plot_event_gallery(event_df[event_df["source_id"].isin(sample_frames.keys())], sample_frames)

    summary = {
        "sources": int(len(results)),
        "rows": int(profile_df["rows"].sum()),
        "events": int(len(event_df)),
        "core_event_scenarios": int(len(scenario_df)),
        "audit_excluded_sources": audit_df.loc[audit_df["audit_status"] != "ok", "source_id"].tolist(),
        "white_noise_rejections_p_lt_0_001": int((whiteness_df["ljung_box_p"] < 0.001).sum()),
        "top_risk_sources": ranking_df[["source_id", "risk_score"]].head(5).to_dict(orient="records"),
        "top_core_risk_sources": ranking_df.loc[
            ranking_df["analysis_tier"] == "core_long_series", ["source_id", "risk_score"]
        ].head(5).to_dict(orient="records"),
        "outputs": {
            "tables": str(TABLES.relative_to(ROOT)),
            "figures": str(FIGURES.relative_to(ROOT)),
            "events": str(EVENTS.relative_to(ROOT)),
        },
    }
    (OUT / "problem1_run_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Problem 1 frequency risk accounting and event identification.")
    parser.add_argument(
        "--sources",
        nargs="*",
        default=None,
        help="Optional source_id list for a quicker partial run.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    configure_matplotlib()
    ensure_dirs()
    part_index = read_part_index(args.sources)
    source_ids = part_index["source_id"].drop_duplicates().tolist()
    representatives = select_representatives(source_ids)
    results = []
    for source_id in source_ids:
        print(f"[Problem 1] processing {source_id}", flush=True)
        results.append(process_source(part_index, source_id))
    write_outputs(results, representatives)
    print(f"[Problem 1] wrote outputs to {OUT}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
