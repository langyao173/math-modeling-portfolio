from __future__ import annotations

import argparse
import json
import math
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from pandas.errors import PerformanceWarning
from scipy.special import logit
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
PARTS = PROCESSED / "frequency_1min_parts"
PROBLEM1 = ROOT / "results" / "problem1"
P1_TABLES = PROBLEM1 / "tables"
P1_EVENTS = PROBLEM1 / "events"

OUT = ROOT / "results" / "problem2"
TABLES = OUT / "tables"
FIGURES = OUT / "figures"
PREDICTIONS = OUT / "predictions"

AUDIT_CUTOFF_TIMESTAMP = pd.Timestamp("2026-06-11 23:59:59")
RISK_CAP = 3.0
TRAIN_FRAC = 0.60
CAL_FRAC = 0.70
HORIZONS = [5, 15, 30, 60]
MAIN_HORIZON = 60
RNG = np.random.default_rng(20250611)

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

SOURCE_LABELS = {
    "de_netztransparenz_2020_2022": "DE-Netz 2020-2022",
    "de_transnetbw_zenodo_2012_2019": "DE-TransnetBW 2012-2019",
    "gb_nationalgrid_zenodo_2014_2019": "GB-NationalGrid 2014-2019",
    "fr_rte_delta_10s_2015_2019": "FR-RTE 2015-2019",
    "fi_fingrid_zenodo_2015_2019": "FI-Fingrid 2015-2019",
    "fi_fingrid_2020_2026": "FI-Fingrid 2020-2026",
}

SOURCE_DUMMY_ORDER = list(SOURCE_LABELS)
AREA_DUMMY_ORDER = ["Continental Europe", "GB", "Nordic"]

LAG_FEATURES = [1, 2, 5, 15, 30, 60, 240, 1440]
ROLLING_WINDOWS = [5, 15, 60, 240, 1440]

PALETTE = {
    "gbdt": "#0072B2",
    "calibrated": "#009E73",
    "logistic": "#D55E00",
    "daily": "#CC79A7",
    "boundary": "#E69F00",
    "persistence": "#666666",
    "quantile": "#56B4E9",
    "risk": "#9B1C1C",
}


@dataclass
class HorizonModels:
    horizon: int
    feature_cols: list[str]
    event_model: lgb.LGBMClassifier
    event_calibrator: IsotonicRegression
    start_model: lgb.LGBMClassifier
    start_calibrator: IsotonicRegression
    logistic_model: object
    quantile_models: dict[float, lgb.LGBMRegressor]
    conformal_delta: float
    event_threshold_95: float
    start_threshold_95: float


def setup_matplotlib() -> None:
    font_candidates = [
        "Microsoft YaHei",
        "SimHei",
        "Noto Sans CJK SC",
        "Source Han Sans SC",
        "Arial Unicode MS",
    ]
    installed = {font_manager.FontProperties(fname=f).get_name() for f in font_manager.findSystemFonts()}
    for name in font_candidates:
        if name in installed:
            plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            break
    plt.rcParams.update(
        {
            "axes.unicode_minus": False,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "axes.edgecolor": "#333333",
            "axes.labelcolor": "#222222",
            "xtick.color": "#333333",
            "ytick.color": "#333333",
            "grid.color": "#DDDDDD",
            "grid.linewidth": 0.6,
            "axes.grid": True,
        }
    )


def ensure_dirs() -> None:
    for path in [TABLES, FIGURES, PREDICTIONS]:
        path.mkdir(parents=True, exist_ok=True)


def read_part_index(sources: list[str]) -> pd.DataFrame:
    index = pd.read_csv(PROCESSED / "frequency_1min_part_index.csv")
    index = index[index["source_id"].isin(sources)].copy()
    index["parquet_path"] = index["parquet_path"].map(lambda value: PROCESSED / str(value))
    return index.sort_values(["source_id", "start_timestamp", "part_no"])


def expected_samples_per_minute(resolution: str | float | int) -> float:
    text = str(resolution).lower()
    if "10hz" in text or "10 hz" in text:
        return 600.0
    if "1s" in text or "1 sec" in text:
        return 60.0
    if "10s" in text or "10 sec" in text:
        return 6.0
    return np.nan


def short_source(source_id: str) -> str:
    return SOURCE_LABELS.get(source_id, source_id)


def select_core_sources(max_sources: int | None = None) -> list[str]:
    ranking = pd.read_csv(P1_TABLES / "regional_risk_ranking.csv")
    core = ranking[
        (ranking["analysis_tier"] == "core_long_series")
        & (ranking["audit_status"] == "ok")
        & (ranking["source_id"].isin(SOURCE_LABELS))
    ].copy()
    core = core.sort_values("risk_score", ascending=False)
    sources = core["source_id"].tolist()
    if max_sources is not None:
        sources = sources[:max_sources]
    return sources


def read_source_frame(part_index: pd.DataFrame, source_id: str) -> pd.DataFrame:
    paths = part_index.loc[part_index["source_id"] == source_id, "parquet_path"].tolist()
    frames = [pd.read_parquet(path, columns=FREQUENCY_COLUMNS) for path in paths]
    df = pd.concat(frames, ignore_index=True)
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["timestamp", "frequency_deviation_mean_mhz"])
    df = df[df["timestamp"] <= AUDIT_CUTOFF_TIMESTAMP]
    df = df.sort_values("timestamp")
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
    return df.reset_index(drop=True)


def future_roll_max(series: pd.Series, horizon: int) -> pd.Series:
    return series.shift(-1).iloc[::-1].rolling(horizon, min_periods=1).max().iloc[::-1]


def future_roll_sum(series: pd.Series, horizon: int) -> pd.Series:
    return series.shift(-1).iloc[::-1].rolling(horizon, min_periods=1).sum().iloc[::-1]


def make_event_marks(df: pd.DataFrame, events: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    n = len(df)
    starts = np.zeros(n, dtype=np.int8)
    active_diff = np.zeros(n + 1, dtype=np.int32)
    if events.empty:
        return starts, starts.copy()
    timestamps = df["timestamp"].to_numpy(dtype="datetime64[ns]")
    for row in events.itertuples(index=False):
        start = np.datetime64(pd.Timestamp(row.start_timestamp), "ns")
        end = np.datetime64(pd.Timestamp(row.end_timestamp), "ns")
        lo = int(np.searchsorted(timestamps, start, side="left"))
        hi = int(np.searchsorted(timestamps, end, side="right")) - 1
        if 0 <= lo < n:
            starts[lo] = 1
        if 0 <= lo < n and hi >= lo:
            hi = min(hi, n - 1)
            active_diff[lo] += 1
            active_diff[hi + 1] -= 1
    active = (np.cumsum(active_diff[:-1]) > 0).astype(np.int8)
    return starts, active


def build_source_frame(
    source_id: str,
    part_index: pd.DataFrame,
    thresholds: pd.DataFrame,
    ranking: pd.DataFrame,
    boundary_summary: pd.DataFrame,
    events: pd.DataFrame,
) -> pd.DataFrame:
    df = read_source_frame(part_index, source_id)
    thr = thresholds[thresholds["source_id"] == source_id].iloc[0].to_dict()
    rank = ranking[ranking["source_id"] == source_id].iloc[0].to_dict()
    source_events = events[events["source_id"] == source_id].copy()

    df["x_mhz"] = df["frequency_deviation_mean_mhz"].astype(float)
    df["abs_x_mhz"] = df["x_mhz"].abs()
    df["dt_seconds"] = df["timestamp"].diff().dt.total_seconds()
    valid_gap = df["dt_seconds"].between(30, 90)
    df["rocof_mhz_per_s"] = np.where(valid_gap, df["x_mhz"].diff() / df["dt_seconds"], np.nan)
    df["abs_rocof_mhz_per_s"] = np.abs(df["rocof_mhz_per_s"])
    df["rolling_std_60min_mhz"] = df["x_mhz"].rolling(60, min_periods=15).std()
    df["range_mhz"] = df["frequency_range_mhz"].astype(float).clip(lower=0)

    resolution = df["original_resolution"].dropna().iloc[0] if df["original_resolution"].notna().any() else ""
    expected = expected_samples_per_minute(resolution)
    if math.isfinite(expected):
        df["low_sample_flag"] = (df["sample_count"].astype(float) < 0.8 * expected).astype(np.int8)
    else:
        df["low_sample_flag"] = 0

    x99 = max(float(thr["abs_x_mhz_q0990"]), 1e-9)
    r99 = max(float(thr["abs_rocof_mhz_per_s_q0990"]), 1e-12)
    std99 = max(float(thr["rolling_std_60min_mhz_q0990"]), 1e-9)
    range99 = max(float(thr["range_mhz_q0990"]), 1e-9)
    ri99 = max(float(thr["risk_index_q0990"]), 1e-9)
    ri995 = max(float(thr["risk_index_q0995"]), ri99)

    df["x_norm"] = (df["x_mhz"] / x99).astype("float32")
    df["abs_x_norm"] = (df["abs_x_mhz"] / x99).astype("float32")
    df["rocof_norm"] = (df["rocof_mhz_per_s"] / r99).replace([np.inf, -np.inf], np.nan).fillna(0).astype("float32")
    df["abs_rocof_norm"] = (df["abs_rocof_mhz_per_s"] / r99).replace([np.inf, -np.inf], np.nan).fillna(0).astype("float32")
    df["volatility_norm"] = (df["rolling_std_60min_mhz"] / std99).replace([np.inf, -np.inf], np.nan).fillna(0).astype("float32")
    df["range_norm"] = (df["range_mhz"] / range99).replace([np.inf, -np.inf], np.nan).fillna(0).astype("float32")
    df["z_x"] = df["abs_x_norm"].clip(upper=RISK_CAP)
    df["z_rocof"] = df["abs_rocof_norm"].clip(upper=RISK_CAP)
    df["z_volatility"] = df["volatility_norm"].clip(upper=RISK_CAP)
    df["z_range"] = df["range_norm"].clip(upper=RISK_CAP)
    df["z_duration"] = (df["abs_x_mhz"] > x99).astype(float).rolling(60, min_periods=1).mean().astype("float32")
    df["risk_index"] = (
        df[["z_x", "z_rocof", "z_volatility", "z_range", "z_duration"]].sum(axis=1) / 5.0
    ).astype("float32")

    minute_of_day = df["timestamp"].dt.hour * 60 + df["timestamp"].dt.minute
    df["minute_of_day"] = minute_of_day.astype(np.int16)
    df["day_of_week"] = df["timestamp"].dt.dayofweek.astype(np.int8)
    df["hour"] = df["timestamp"].dt.hour.astype(np.int8)
    df["minute_sin"] = np.sin(2 * np.pi * minute_of_day / 1440).astype("float32")
    df["minute_cos"] = np.cos(2 * np.pi * minute_of_day / 1440).astype("float32")
    df["dow_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7).astype("float32")
    df["dow_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7).astype("float32")
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24).astype("float32")
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24).astype("float32")
    for period in [15, 30, 60]:
        remainder = (minute_of_day % period).astype(np.int16)
        to_next = ((period - remainder) % period).astype(np.int16)
        df[f"mins_since_boundary_{period}"] = (remainder / period).astype("float32")
        df[f"mins_to_next_boundary_{period}"] = (to_next / period).astype("float32")
        df[f"boundary_{period}min"] = ((remainder <= 1) | (to_next <= 1)).astype(np.int8)

    starts, active = make_event_marks(df, source_events)
    df["event_start_flag"] = starts
    df["event_active_flag"] = active
    df["ri99_source"] = np.float32(ri99)
    df["ri995_source"] = np.float32(ri995)
    df["theta_x99_source"] = np.float32(x99)
    df["theta_rocof99_source"] = np.float32(r99)
    df["source_risk_score"] = np.float32(rank.get("risk_score", np.nan))
    df["source_boundary_sensitivity"] = np.float32(rank.get("boundary_sensitivity", np.nan))
    df["events_per_day"] = np.float32(rank.get("events_per_day", np.nan))
    df["sample_count_log"] = np.log1p(df["sample_count"].astype(float).fillna(0)).astype("float32")

    source_boundary = boundary_summary[boundary_summary["source_id"] == source_id]
    for period in [15, 30, 60]:
        value = source_boundary.loc[source_boundary["boundary_period_min"] == period, "risk_ratio"]
        df[f"source_be_{period}"] = np.float32(value.mean() if len(value) else np.nan)

    for sid in SOURCE_DUMMY_ORDER:
        df[f"src_{sid}"] = np.int8(source_id == sid)
    area = str(df["synchronous_area"].iloc[0])
    for item in AREA_DUMMY_ORDER:
        df[f"area_{item.replace(' ', '_')}"] = np.int8(area == item)

    for lag in LAG_FEATURES:
        df[f"x_norm_lag{lag}"] = df["x_norm"].shift(lag).astype("float32")
        df[f"ri_lag{lag}"] = df["risk_index"].shift(lag).astype("float32")
        if lag <= 60:
            df[f"rocof_norm_lag{lag}"] = df["rocof_norm"].shift(lag).astype("float32")
    for window in ROLLING_WINDOWS:
        df[f"x_mean_{window}"] = df["x_norm"].rolling(window, min_periods=max(3, window // 4)).mean().astype("float32")
        df[f"x_std_{window}"] = df["x_norm"].rolling(window, min_periods=max(3, window // 4)).std().astype("float32")
        df[f"ri_max_{window}"] = df["risk_index"].rolling(window, min_periods=max(3, window // 4)).max().astype("float32")
        df[f"ri_area_{window}"] = (
            (df["risk_index"] - ri99).clip(lower=0).rolling(window, min_periods=1).sum().astype("float32")
        )
        df[f"x_slope_proxy_{window}"] = ((df["x_norm"] - df["x_norm"].shift(window)) / window).astype("float32")

    n = len(df)
    train_end = int(n * TRAIN_FRAC)
    cal_end = int(n * CAL_FRAC)
    split = np.full(n, "test", dtype=object)
    split[:train_end] = "train"
    split[train_end:cal_end] = "cal"
    df["split"] = split

    for horizon in HORIZONS:
        df[f"future_max_ri_h{horizon}"] = future_roll_max(df["risk_index"], horizon).astype("float32")
        df[f"future_max_abs_x_h{horizon}"] = future_roll_max(df["abs_x_norm"], horizon).astype("float32")
        df[f"future_max_abs_rocof_h{horizon}"] = future_roll_max(df["abs_rocof_norm"], horizon).astype("float32")
        df[f"y_event_h{horizon}"] = (df[f"future_max_ri_h{horizon}"] > ri995).astype(np.int8)
        df[f"future_event_start_h{horizon}"] = (future_roll_sum(df["event_start_flag"], horizon) > 0).astype(np.int8)
        eligible = (df["event_active_flag"] == 0) & (df["risk_index"] < ri99)
        df[f"start_eligible_h{horizon}"] = eligible.astype(np.int8)
        df[f"y_start_h{horizon}"] = (df[f"future_event_start_h{horizon}"] & eligible).astype(np.int8)
        future_time = df["timestamp"].shift(-horizon)
        df[f"valid_h{horizon}"] = (
            future_time.notna()
            & (future_time <= df["timestamp"] + pd.to_timedelta(horizon + 1, unit="min"))
        ).astype(np.int8)

    keep = [
        "timestamp",
        "source_id",
        "synchronous_area",
        "split",
        "minute_of_day",
        "day_of_week",
        "hour",
        "risk_index",
        "ri99_source",
        "ri995_source",
        "event_start_flag",
        "event_active_flag",
    ]
    keep += base_feature_columns()
    for horizon in HORIZONS:
        keep += [
            f"future_max_ri_h{horizon}",
            f"future_max_abs_x_h{horizon}",
            f"future_max_abs_rocof_h{horizon}",
            f"y_event_h{horizon}",
            f"y_start_h{horizon}",
            f"start_eligible_h{horizon}",
            f"valid_h{horizon}",
        ]
    keep = list(dict.fromkeys(keep))
    return df[keep].copy().replace([np.inf, -np.inf], np.nan)


def base_feature_columns() -> list[str]:
    cols = [
        "x_norm",
        "abs_x_norm",
        "rocof_norm",
        "abs_rocof_norm",
        "volatility_norm",
        "range_norm",
        "z_duration",
        "risk_index",
        "sample_count_log",
        "low_sample_flag",
        "minute_sin",
        "minute_cos",
        "dow_sin",
        "dow_cos",
        "hour_sin",
        "hour_cos",
        "boundary_15min",
        "boundary_30min",
        "boundary_60min",
        "mins_since_boundary_15",
        "mins_to_next_boundary_15",
        "mins_since_boundary_30",
        "mins_to_next_boundary_30",
        "mins_since_boundary_60",
        "mins_to_next_boundary_60",
        "theta_x99_source",
        "theta_rocof99_source",
        "source_risk_score",
        "source_boundary_sensitivity",
        "events_per_day",
        "source_be_15",
        "source_be_30",
        "source_be_60",
    ]
    cols += [f"src_{sid}" for sid in SOURCE_DUMMY_ORDER]
    cols += [f"area_{item.replace(' ', '_')}" for item in AREA_DUMMY_ORDER]
    for lag in LAG_FEATURES:
        cols += [f"x_norm_lag{lag}", f"ri_lag{lag}"]
        if lag <= 60:
            cols += [f"rocof_norm_lag{lag}"]
    for window in ROLLING_WINDOWS:
        cols += [
            f"x_mean_{window}",
            f"x_std_{window}",
            f"ri_max_{window}",
            f"ri_area_{window}",
            f"x_slope_proxy_{window}",
        ]
    return cols


def valid_model_rows(df: pd.DataFrame, horizon: int, feature_cols: list[str], task: str) -> pd.Series:
    mask = (df[f"valid_h{horizon}"] == 1) & df[feature_cols].notna().all(axis=1)
    if task == "start":
        mask &= df[f"start_eligible_h{horizon}"] == 1
    return mask


def stratified_sample(
    df: pd.DataFrame,
    label_col: str,
    max_neg: int,
    max_pos: int | None = None,
    random_state: int = 20250611,
) -> pd.DataFrame:
    pos = df[df[label_col] == 1]
    neg = df[df[label_col] == 0]
    if max_pos is not None and len(pos) > max_pos:
        pos = pos.sample(max_pos, random_state=random_state)
    if len(neg) > max_neg:
        neg = neg.sample(max_neg, random_state=random_state)
    out = pd.concat([pos, neg], ignore_index=True)
    return out.sample(frac=1.0, random_state=random_state).reset_index(drop=True)


def collect_training_data(
    sources: list[str],
    max_train_neg_per_source: int,
    max_cal_per_source: int,
) -> tuple[
    dict[int, pd.DataFrame],
    dict[int, pd.DataFrame],
    dict[int, pd.DataFrame],
    dict[int, pd.DataFrame],
    pd.DataFrame,
    dict[str, pd.DataFrame],
]:
    part_index = read_part_index(sources)
    thresholds = pd.read_csv(P1_TABLES / "thresholds_by_source.csv")
    ranking = pd.read_csv(P1_TABLES / "regional_risk_ranking.csv")
    boundary = pd.read_csv(P1_TABLES / "boundary_effects.csv")
    boundary_summary = boundary[boundary["metric"] == "综合风险"].copy()
    events = pd.read_csv(P1_EVENTS / "extreme_event_library.csv", parse_dates=["start_timestamp", "end_timestamp"])

    feature_cols = base_feature_columns()
    event_train = {h: [] for h in HORIZONS}
    start_train = {h: [] for h in HORIZONS}
    cal_frames = {h: [] for h in HORIZONS}
    q_train = {h: [] for h in HORIZONS}
    target_rows = []
    baseline_maps: dict[str, list[pd.DataFrame]] = {f"daily_h{h}": [] for h in HORIZONS}
    baseline_maps.update({f"boundary_h{h}": [] for h in HORIZONS})

    for source_id in sources:
        print(f"[problem2] Feature pass: {source_id}")
        df = build_source_frame(source_id, part_index, thresholds, ranking, boundary_summary, events)
        for horizon in HORIZONS:
            mask_event = valid_model_rows(df, horizon, feature_cols, "event")
            mask_start = valid_model_rows(df, horizon, feature_cols, "start")
            for split_name, mask in [
                ("train", df["split"].eq("train") & mask_event),
                ("cal", df["split"].eq("cal") & mask_event),
                ("test", df["split"].eq("test") & mask_event),
            ]:
                sub = df.loc[mask]
                target_rows.append(
                    {
                        "source_id": source_id,
                        "source_label": short_source(source_id),
                        "horizon_min": horizon,
                        "split": split_name,
                        "rows": int(len(sub)),
                        "event_positive_rate": float(sub[f"y_event_h{horizon}"].mean()) if len(sub) else np.nan,
                        "start_eligible_rows": int(((df["split"] == split_name) & mask_start).sum()),
                        "start_positive_rate": float(
                            df.loc[(df["split"] == split_name) & mask_start, f"y_start_h{horizon}"].mean()
                        )
                        if ((df["split"] == split_name) & mask_start).any()
                        else np.nan,
                        "future_ri_mean": float(sub[f"future_max_ri_h{horizon}"].mean()) if len(sub) else np.nan,
                        "future_ri_q95": float(sub[f"future_max_ri_h{horizon}"].quantile(0.95)) if len(sub) else np.nan,
                    }
                )

            train_event_cols = list(
                dict.fromkeys(
                    feature_cols
                    + [
                        f"y_event_h{horizon}",
                        f"future_max_ri_h{horizon}",
                        "minute_of_day",
                        "day_of_week",
                        "hour",
                        "source_id",
                        "boundary_15min",
                        "boundary_30min",
                        "boundary_60min",
                    ]
                )
            )
            train_event = df.loc[df["split"].eq("train") & mask_event, train_event_cols]
            event_train[horizon].append(
                stratified_sample(train_event, f"y_event_h{horizon}", max_neg=max_train_neg_per_source)
            )
            q_train[horizon].append(
                train_event.sample(
                    min(len(train_event), max_train_neg_per_source * 2),
                    random_state=20250611 + horizon,
                )
                if len(train_event)
                else train_event
            )

            train_start_cols = list(dict.fromkeys(feature_cols + [f"y_start_h{horizon}", "source_id"]))
            train_start = df.loc[df["split"].eq("train") & mask_start, train_start_cols]
            start_train[horizon].append(
                stratified_sample(train_start, f"y_start_h{horizon}", max_neg=max_train_neg_per_source)
            )

            cal = df.loc[df["split"].eq("cal") & (mask_event | mask_start)].copy()
            if len(cal) > max_cal_per_source:
                cal = cal.sample(max_cal_per_source, random_state=20250611 + horizon)
            cal_frames[horizon].append(cal)

            train_all = df.loc[df["split"].eq("train") & mask_event].copy()
            if len(train_all):
                source_rate = float(train_all[f"y_event_h{horizon}"].mean())
                daily = (
                    train_all.groupby(["source_id", "minute_of_day", "day_of_week"], as_index=False)[
                        f"y_event_h{horizon}"
                    ]
                    .agg(["mean", "count"])
                    .reset_index()
                    .rename(columns={"mean": "daily_rate", "count": "daily_count"})
                )
                daily["source_rate"] = source_rate
                baseline_maps[f"daily_h{horizon}"].append(daily)
                boundary_group = (
                    train_all.groupby(
                        ["source_id", "hour", "boundary_15min", "boundary_30min", "boundary_60min"],
                        as_index=False,
                    )[f"y_event_h{horizon}"]
                    .agg(["mean", "count"])
                    .reset_index()
                    .rename(columns={"mean": "boundary_rate", "count": "boundary_count"})
                )
                boundary_group["source_rate"] = source_rate
                baseline_maps[f"boundary_h{horizon}"].append(boundary_group)

    event_train = {h: pd.concat(parts, ignore_index=True) for h, parts in event_train.items()}
    start_train = {h: pd.concat(parts, ignore_index=True) for h, parts in start_train.items()}
    cal_frames = {h: pd.concat(parts, ignore_index=True) for h, parts in cal_frames.items()}
    q_train = {h: pd.concat(parts, ignore_index=True) for h, parts in q_train.items()}
    target_summary = pd.DataFrame(target_rows)
    baseline_final: dict[str, pd.DataFrame] = {}
    for key, parts in baseline_maps.items():
        baseline_final[key] = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    return event_train, start_train, cal_frames, q_train, target_summary, baseline_final


def fit_isotonic(raw_score: np.ndarray, y: np.ndarray) -> IsotonicRegression:
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    if len(np.unique(y)) < 2:
        iso.fit([0.0, 1.0], [float(np.mean(y)), float(np.mean(y))])
    else:
        iso.fit(raw_score, y)
    return iso


def train_models(
    event_train: dict[int, pd.DataFrame],
    start_train: dict[int, pd.DataFrame],
    cal_frames: dict[int, pd.DataFrame],
    q_train: dict[int, pd.DataFrame],
    feature_cols: list[str],
) -> dict[int, HorizonModels]:
    models = {}
    for horizon in HORIZONS:
        print(f"[problem2] Training horizon H={horizon}")
        y_event = event_train[horizon][f"y_event_h{horizon}"].astype(int)
        sample_weight = 1.0 + 2.0 * np.maximum(
            event_train[horizon][f"future_max_ri_h{horizon}"].astype(float)
            - event_train[horizon]["risk_index"].astype(float),
            0,
        )
        event_model = lgb.LGBMClassifier(
            objective="binary",
            n_estimators=260,
            learning_rate=0.045,
            num_leaves=31,
            max_depth=-1,
            subsample=0.85,
            colsample_bytree=0.85,
            min_child_samples=60,
            reg_lambda=1.0,
            random_state=20250611 + horizon,
            n_jobs=-1,
            verbosity=-1,
        )
        event_model.fit(event_train[horizon][feature_cols], y_event, sample_weight=sample_weight)

        y_start = start_train[horizon][f"y_start_h{horizon}"].astype(int)
        start_model = lgb.LGBMClassifier(
            objective="binary",
            n_estimators=240,
            learning_rate=0.045,
            num_leaves=31,
            subsample=0.85,
            colsample_bytree=0.85,
            min_child_samples=60,
            reg_lambda=1.0,
            random_state=20250701 + horizon,
            n_jobs=-1,
            verbosity=-1,
        )
        start_model.fit(start_train[horizon][feature_cols], y_start)

        log_cols = logistic_feature_subset(feature_cols)
        logistic_train = event_train[horizon]
        if len(logistic_train) > 300_000:
            logistic_train = logistic_train.sample(300_000, random_state=20250801 + horizon)
        logistic_model = make_pipeline(
            StandardScaler(with_mean=True),
            LogisticRegression(class_weight="balanced", max_iter=500, n_jobs=-1, solver="lbfgs"),
        )
        logistic_model.fit(logistic_train[log_cols], logistic_train[f"y_event_h{horizon}"].astype(int))

        cal = cal_frames[horizon]
        event_mask = valid_model_rows(cal, horizon, feature_cols, "event")
        start_mask = valid_model_rows(cal, horizon, feature_cols, "start")
        raw_event_cal = event_model.predict_proba(cal.loc[event_mask, feature_cols])[:, 1]
        raw_start_cal = start_model.predict_proba(cal.loc[start_mask, feature_cols])[:, 1]
        event_calibrator = fit_isotonic(raw_event_cal, cal.loc[event_mask, f"y_event_h{horizon}"].astype(int).to_numpy())
        start_calibrator = fit_isotonic(raw_start_cal, cal.loc[start_mask, f"y_start_h{horizon}"].astype(int).to_numpy())
        event_threshold_95 = float(np.quantile(event_calibrator.transform(raw_event_cal), 0.95))
        start_threshold_95 = float(np.quantile(start_calibrator.transform(raw_start_cal), 0.95))

        quantile_models = {}
        for alpha in [0.05, 0.50, 0.95]:
            q_model = lgb.LGBMRegressor(
                objective="quantile",
                alpha=alpha,
                n_estimators=220,
                learning_rate=0.05,
                num_leaves=31,
                subsample=0.85,
                colsample_bytree=0.85,
                min_child_samples=80,
                reg_lambda=1.0,
                random_state=20250901 + int(alpha * 1000) + horizon,
                n_jobs=-1,
                verbosity=-1,
            )
            q_model.fit(q_train[horizon][feature_cols], q_train[horizon][f"future_max_ri_h{horizon}"])
            quantile_models[alpha] = q_model

        q05 = quantile_models[0.05].predict(cal.loc[event_mask, feature_cols])
        q95 = quantile_models[0.95].predict(cal.loc[event_mask, feature_cols])
        yq = cal.loc[event_mask, f"future_max_ri_h{horizon}"].to_numpy()
        nonconformity = np.maximum.reduce([q05 - yq, yq - q95, np.zeros_like(yq)])
        conformal_delta = float(np.quantile(nonconformity, 0.90)) if len(nonconformity) else 0.0

        models[horizon] = HorizonModels(
            horizon=horizon,
            feature_cols=feature_cols,
            event_model=event_model,
            event_calibrator=event_calibrator,
            start_model=start_model,
            start_calibrator=start_calibrator,
            logistic_model=logistic_model,
            quantile_models=quantile_models,
            conformal_delta=conformal_delta,
            event_threshold_95=event_threshold_95,
            start_threshold_95=start_threshold_95,
        )
    return models


def logistic_feature_subset(feature_cols: list[str]) -> list[str]:
    keep_prefixes = (
        "x_norm",
        "ri_lag",
        "rocof_norm_lag",
        "boundary_",
        "minute_",
        "dow_",
        "hour_",
        "src_",
        "area_",
    )
    keep_exact = {
        "risk_index",
        "abs_x_norm",
        "abs_rocof_norm",
        "volatility_norm",
        "range_norm",
        "z_duration",
        "source_risk_score",
        "source_boundary_sensitivity",
    }
    cols = [col for col in feature_cols if col in keep_exact or col.startswith(keep_prefixes)]
    return cols


def metric_row(
    model_name: str,
    horizon: int,
    y: np.ndarray,
    score: np.ndarray,
    task: str,
    n_rows: int,
) -> dict:
    clean = np.isfinite(score)
    y = y[clean].astype(int)
    score = np.clip(score[clean], 1e-6, 1 - 1e-6)
    if len(y) == 0:
        return {}
    if len(np.unique(y)) < 2:
        roc = np.nan
        pr = np.nan
        ll = np.nan
    else:
        roc = float(roc_auc_score(y, score))
        pr = float(average_precision_score(y, score))
        ll = float(log_loss(y, score, labels=[0, 1]))
    top1 = capture_at_k(y, score, 0.01)
    top5 = capture_at_k(y, score, 0.05)
    return {
        "task": task,
        "model": model_name,
        "horizon_min": horizon,
        "rows": int(n_rows),
        "positive_rate": float(np.mean(y)),
        "roc_auc": roc,
        "pr_auc": pr,
        "brier": float(brier_score_loss(y, score)),
        "log_loss": ll,
        "capture_at_1pct": top1,
        "capture_at_5pct": top5,
    }


def capture_at_k(y: np.ndarray, score: np.ndarray, fraction: float) -> float:
    positives = int(np.sum(y == 1))
    if positives == 0 or len(y) == 0:
        return np.nan
    k = max(1, int(math.ceil(len(y) * fraction)))
    top = np.argpartition(score, -k)[-k:]
    return float(np.sum(y[top] == 1) / positives)


def pinball_loss(y: np.ndarray, pred: np.ndarray, alpha: float) -> float:
    err = y - pred
    return float(np.mean(np.maximum(alpha * err, (alpha - 1) * err)))


def apply_daily_baseline(df: pd.DataFrame, daily_map: pd.DataFrame, horizon: int) -> np.ndarray:
    cols = ["source_id", "minute_of_day", "day_of_week"]
    merged = df[cols].merge(daily_map, on=cols, how="left")
    score = merged["daily_rate"].fillna(merged["source_rate"]).fillna(df[f"y_event_h{horizon}"].mean())
    return score.to_numpy(dtype=float)


def apply_boundary_baseline(df: pd.DataFrame, boundary_map: pd.DataFrame, horizon: int) -> np.ndarray:
    cols = ["source_id", "hour", "boundary_15min", "boundary_30min", "boundary_60min"]
    merged = df[cols].merge(boundary_map, on=cols, how="left")
    score = merged["boundary_rate"].fillna(merged["source_rate"]).fillna(df[f"y_event_h{horizon}"].mean())
    return score.to_numpy(dtype=float)


def evaluate_models(
    sources: list[str],
    models: dict[int, HorizonModels],
    baseline_maps: dict[str, pd.DataFrame],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    part_index = read_part_index(sources)
    thresholds = pd.read_csv(P1_TABLES / "thresholds_by_source.csv")
    ranking = pd.read_csv(P1_TABLES / "regional_risk_ranking.csv")
    boundary = pd.read_csv(P1_TABLES / "boundary_effects.csv")
    boundary_summary = boundary[boundary["metric"] == "综合风险"].copy()
    events = pd.read_csv(P1_EVENTS / "extreme_event_library.csv", parse_dates=["start_timestamp", "end_timestamp"])
    feature_cols = base_feature_columns()
    log_cols = logistic_feature_subset(feature_cols)

    metric_rows = []
    quantile_rows = []
    reliability_parts = []
    pr_parts = []
    trigger_parts = []
    prediction_sample_parts = []

    for source_id in sources:
        print(f"[problem2] Evaluation pass: {source_id}")
        df = build_source_frame(source_id, part_index, thresholds, ranking, boundary_summary, events)
        for horizon, fitted in models.items():
            event_mask = df["split"].eq("test") & valid_model_rows(df, horizon, feature_cols, "event")
            start_mask = df["split"].eq("test") & valid_model_rows(df, horizon, feature_cols, "start")
            test_event = df.loc[event_mask].copy()
            test_start = df.loc[start_mask].copy()
            if test_event.empty:
                continue

            y_event = test_event[f"y_event_h{horizon}"].astype(int).to_numpy()
            persistence = (test_event["risk_index"] > test_event["ri99_source"]).astype(float).to_numpy()
            daily = apply_daily_baseline(test_event, baseline_maps[f"daily_h{horizon}"], horizon)
            boundary_score = apply_boundary_baseline(test_event, baseline_maps[f"boundary_h{horizon}"], horizon)
            logistic_score = fitted.logistic_model.predict_proba(test_event[log_cols])[:, 1]
            raw_event = fitted.event_model.predict_proba(test_event[feature_cols])[:, 1]
            cal_event = fitted.event_calibrator.transform(raw_event)

            metric_rows.extend(
                [
                    metric_row("Persistence", horizon, y_event, persistence, "风险窗口", len(test_event)),
                    metric_row("Daily profile", horizon, y_event, daily, "风险窗口", len(test_event)),
                    metric_row("Boundary hazard", horizon, y_event, boundary_score, "风险窗口", len(test_event)),
                    metric_row("Logistic-AR", horizon, y_event, logistic_score, "风险窗口", len(test_event)),
                    metric_row("GBDT", horizon, y_event, raw_event, "风险窗口", len(test_event)),
                    metric_row("Calibrated GBDT", horizon, y_event, cal_event, "风险窗口", len(test_event)),
                ]
            )

            if not test_start.empty:
                y_start = test_start[f"y_start_h{horizon}"].astype(int).to_numpy()
                raw_start = fitted.start_model.predict_proba(test_start[feature_cols])[:, 1]
                cal_start = fitted.start_calibrator.transform(raw_start)
                start_persistence = (test_start["risk_index"] > test_start["ri99_source"]).astype(float).to_numpy()
                metric_rows.extend(
                    [
                        metric_row("Persistence", horizon, y_start, start_persistence, "提前预警", len(test_start)),
                        metric_row("Calibrated GBDT", horizon, y_start, cal_start, "提前预警", len(test_start)),
                    ]
                )

                if horizon == MAIN_HORIZON:
                    triggers = test_start.loc[cal_start >= fitted.start_threshold_95, ["timestamp", "source_id"]].copy()
                    triggers["horizon_min"] = horizon
                    triggers["calibrated_start_probability"] = cal_start[cal_start >= fitted.start_threshold_95]
                    triggers["threshold"] = fitted.start_threshold_95
                    triggers["source_label"] = short_source(source_id)
                    trigger_parts.append(triggers)

            q05 = fitted.quantile_models[0.05].predict(test_event[feature_cols])
            q50 = fitted.quantile_models[0.50].predict(test_event[feature_cols])
            q95 = fitted.quantile_models[0.95].predict(test_event[feature_cols])
            yq = test_event[f"future_max_ri_h{horizon}"].to_numpy(dtype=float)
            lo = q05 - fitted.conformal_delta
            hi = q95 + fitted.conformal_delta
            quantile_rows.append(
                {
                    "horizon_min": horizon,
                    "source_id": source_id,
                    "source_label": short_source(source_id),
                    "rows": int(len(test_event)),
                    "pinball_05": pinball_loss(yq, q05, 0.05),
                    "pinball_50": pinball_loss(yq, q50, 0.50),
                    "pinball_95": pinball_loss(yq, q95, 0.95),
                    "interval_90_picp": float(np.mean((yq >= lo) & (yq <= hi))),
                    "interval_90_mpiw": float(np.mean(hi - lo)),
                    "conformal_delta": fitted.conformal_delta,
                }
            )

            if horizon in [15, 60]:
                reliability_parts.append(make_reliability_frame(y_event, cal_event, horizon, source_id))
                precision, recall, thresholds_pr = precision_recall_curve(y_event, cal_event)
                pr_parts.append(
                    pd.DataFrame(
                        {
                            "horizon_min": horizon,
                            "source_id": source_id,
                            "precision": precision,
                            "recall": recall,
                            "threshold_index": np.arange(len(precision)),
                        }
                    )
                )

            if horizon == MAIN_HORIZON:
                sample = test_event[
                    ["timestamp", "source_id", f"y_event_h{horizon}", f"future_max_ri_h{horizon}", "risk_index"]
                ].copy()
                if len(sample) > 60_000:
                    sample = sample.sample(60_000, random_state=20250611)
                sample["horizon_min"] = horizon
                raw_series = pd.Series(raw_event, index=test_event.index)
                p_series = pd.Series(cal_event, index=test_event.index)
                q50_series = pd.Series(q50, index=test_event.index)
                q95_series = pd.Series(q95, index=test_event.index)
                sample["p_event_gbdt"] = sample.index.map(raw_series)
                sample["p_event_calibrated"] = sample.index.map(p_series)
                sample["q50_future_ri"] = sample.index.map(q50_series)
                sample["q95_future_ri"] = sample.index.map(q95_series)
                sample = sample.rename(columns={f"y_event_h{horizon}": "y_event", f"future_max_ri_h{horizon}": "future_max_ri"})
                prediction_sample_parts.append(sample.reset_index(drop=True))

    metrics = pd.DataFrame([row for row in metric_rows if row])
    metrics = (
        metrics.groupby(["task", "model", "horizon_min"], as_index=False)
        .agg(
            rows=("rows", "sum"),
            positive_rate=("positive_rate", "mean"),
            roc_auc=("roc_auc", "mean"),
            pr_auc=("pr_auc", "mean"),
            brier=("brier", "mean"),
            log_loss=("log_loss", "mean"),
            capture_at_1pct=("capture_at_1pct", "mean"),
            capture_at_5pct=("capture_at_5pct", "mean"),
        )
        .sort_values(["task", "horizon_min", "model"])
    )
    quantiles = pd.DataFrame(quantile_rows)
    quantiles_agg = (
        quantiles.groupby("horizon_min", as_index=False)
        .agg(
            rows=("rows", "sum"),
            pinball_05=("pinball_05", "mean"),
            pinball_50=("pinball_50", "mean"),
            pinball_95=("pinball_95", "mean"),
            interval_90_picp=("interval_90_picp", "mean"),
            interval_90_mpiw=("interval_90_mpiw", "mean"),
            conformal_delta=("conformal_delta", "mean"),
        )
        if not quantiles.empty
        else pd.DataFrame()
    )
    reliability = pd.concat(reliability_parts, ignore_index=True) if reliability_parts else pd.DataFrame()
    pr_curve = pd.concat(pr_parts, ignore_index=True) if pr_parts else pd.DataFrame()
    triggers = pd.concat(trigger_parts, ignore_index=True) if trigger_parts else pd.DataFrame()
    predictions = pd.concat(prediction_sample_parts, ignore_index=True) if prediction_sample_parts else pd.DataFrame()
    return metrics, quantiles_agg, reliability, pr_curve, triggers, predictions


def make_reliability_frame(y: np.ndarray, p: np.ndarray, horizon: int, source_id: str, bins: int = 10) -> pd.DataFrame:
    y = np.asarray(y).astype(int)
    p = np.asarray(p).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    rows = []
    for b in range(bins):
        lo, hi = edges[b], edges[b + 1]
        if b == bins - 1:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        if mask.any():
            rows.append(
                {
                    "horizon_min": horizon,
                    "source_id": source_id,
                    "bin": b + 1,
                    "confidence": float(p[mask].mean()),
                    "observed_rate": float(y[mask].mean()),
                    "count": int(mask.sum()),
                }
            )
    return pd.DataFrame(rows)


def run_ablation(
    event_train: dict[int, pd.DataFrame],
    cal_frames: dict[int, pd.DataFrame],
    feature_cols: list[str],
) -> pd.DataFrame:
    groups = {
        "Full": feature_cols,
        "No boundary/cycle": [
            c
            for c in feature_cols
            if not (
                c.startswith("boundary_")
                or c.startswith("mins_")
                or c.startswith("minute_")
                or c.startswith("hour_")
                or c.startswith("dow_")
                or c.startswith("source_be_")
            )
        ],
        "No rolling risk": [c for c in feature_cols if not (c.startswith("ri_") or c.startswith("x_std_") or c.startswith("x_slope_"))],
        "No source profile": [
            c
            for c in feature_cols
            if not (c.startswith("src_") or c.startswith("area_") or c.startswith("source_") or c in {"events_per_day"})
        ],
        "Lag-only": [
            c
            for c in feature_cols
            if c.startswith("x_norm_lag")
            or c.startswith("ri_lag")
            or c.startswith("rocof_norm_lag")
            or c in {"risk_index", "x_norm", "rocof_norm", "abs_x_norm", "abs_rocof_norm"}
        ],
    }
    rows = []
    for horizon in [15, 60]:
        cal = cal_frames[horizon]
        for name, cols in groups.items():
            print(f"[problem2] Ablation {name}, H={horizon}")
            train = event_train[horizon]
            y_train = train[f"y_event_h{horizon}"].astype(int)
            model = lgb.LGBMClassifier(
                objective="binary",
                n_estimators=160,
                learning_rate=0.06,
                num_leaves=31,
                subsample=0.85,
                colsample_bytree=0.85,
                min_child_samples=70,
                random_state=20251001 + horizon,
                n_jobs=-1,
                verbosity=-1,
            )
            model.fit(train[cols], y_train)
            mask = valid_model_rows(cal, horizon, cols, "event")
            y = cal.loc[mask, f"y_event_h{horizon}"].astype(int).to_numpy()
            p = model.predict_proba(cal.loc[mask, cols])[:, 1]
            rows.append(
                {
                    "horizon_min": horizon,
                    "feature_set": name,
                    "rows": int(len(y)),
                    "positive_rate": float(np.mean(y)),
                    "pr_auc": float(average_precision_score(y, p)) if len(np.unique(y)) > 1 else np.nan,
                    "brier": float(brier_score_loss(y, np.clip(p, 1e-6, 1 - 1e-6))),
                }
            )
    out = pd.DataFrame(rows)
    if not out.empty:
        full = out[out["feature_set"] == "Full"][["horizon_min", "pr_auc", "brier"]].rename(
            columns={"pr_auc": "full_pr_auc", "brier": "full_brier"}
        )
        out = out.merge(full, on="horizon_min", how="left")
        out["delta_pr_auc_vs_full"] = out["pr_auc"] - out["full_pr_auc"]
        out["delta_brier_vs_full"] = out["brier"] - out["full_brier"]
    return out


def run_cross_region(
    event_train: dict[int, pd.DataFrame],
    cal_frames: dict[int, pd.DataFrame],
    feature_cols: list[str],
) -> pd.DataFrame:
    horizon = 60
    scenarios = [
        ("CE -> GB", ["de_", "fr_"], ["gb_"]),
        ("CE+GB -> Nordic", ["de_", "fr_", "gb_"], ["fi_"]),
        ("Nordic+GB -> CE", ["fi_", "gb_"], ["de_", "fr_"]),
    ]
    rows = []
    train_all = event_train[horizon]
    cal = cal_frames[horizon]
    for name, train_prefixes, test_prefixes in scenarios:
        train_mask = train_all["source_id"].map(lambda s: any(str(s).startswith(p) for p in train_prefixes))
        test_mask = cal["source_id"].map(lambda s: any(str(s).startswith(p) for p in test_prefixes))
        train = train_all.loc[train_mask]
        test = cal.loc[test_mask & valid_model_rows(cal, horizon, feature_cols, "event")]
        if train.empty or test.empty:
            continue
        print(f"[problem2] Cross-region {name}")
        model = lgb.LGBMClassifier(
            objective="binary",
            n_estimators=220,
            learning_rate=0.05,
            num_leaves=31,
            subsample=0.85,
            colsample_bytree=0.85,
            min_child_samples=60,
            random_state=20251101,
            n_jobs=-1,
            verbosity=-1,
        )
        model.fit(train[feature_cols], train[f"y_event_h{horizon}"].astype(int))
        y = test[f"y_event_h{horizon}"].astype(int).to_numpy()
        p = model.predict_proba(test[feature_cols])[:, 1]
        rows.append(
            {
                "scenario": name,
                "horizon_min": horizon,
                "train_rows": int(len(train)),
                "test_rows": int(len(test)),
                "test_positive_rate": float(np.mean(y)),
                "roc_auc": float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else np.nan,
                "pr_auc": float(average_precision_score(y, p)) if len(np.unique(y)) > 1 else np.nan,
                "brier": float(brier_score_loss(y, np.clip(p, 1e-6, 1 - 1e-6))),
            }
        )
    return pd.DataFrame(rows)


def summarize_event_types(sources: list[str]) -> pd.DataFrame:
    events = pd.read_csv(P1_EVENTS / "extreme_event_library.csv")
    events = events[events["source_id"].isin(sources)].copy()
    rows = []
    for (source_id, event_type), sub in events.groupby(["source_id", "event_type"]):
        rows.append(
            {
                "source_id": source_id,
                "source_label": short_source(source_id),
                "event_type": event_type,
                "event_count": int(len(sub)),
                "mean_max_ri": float(sub["max_risk_index"].mean()),
                "median_duration_min": float(sub["duration_min"].median()),
                "boundary_share": float(sub["boundary_flag"].mean()),
            }
        )
    return pd.DataFrame(rows).sort_values(["source_id", "event_count"], ascending=[True, False])


def plot_model_comparison(metrics: pd.DataFrame) -> None:
    task = metrics[(metrics["task"] == "风险窗口") & (metrics["model"].isin(["Persistence", "Daily profile", "Boundary hazard", "Logistic-AR", "Calibrated GBDT"]))]
    if task.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.2), sharex=True)
    color_map = {
        "Persistence": PALETTE["persistence"],
        "Daily profile": PALETTE["daily"],
        "Boundary hazard": PALETTE["boundary"],
        "Logistic-AR": PALETTE["logistic"],
        "Calibrated GBDT": PALETTE["calibrated"],
    }
    for model, sub in task.groupby("model"):
        sub = sub.sort_values("horizon_min")
        axes[0].plot(sub["horizon_min"], sub["pr_auc"], marker="o", lw=2, label=model, color=color_map[model])
        axes[1].plot(sub["horizon_min"], sub["brier"], marker="o", lw=2, label=model, color=color_map[model])
    axes[0].set_title("不同预测窗口的 PR-AUC")
    axes[0].set_ylabel("PR-AUC")
    axes[1].set_title("概率校准后的 Brier 分数")
    axes[1].set_ylabel("Brier")
    for ax in axes:
        ax.set_xlabel("预测窗口 H（分钟）")
        ax.set_xticks(HORIZONS)
    axes[0].legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig08_model_comparison.png", bbox_inches="tight")
    plt.close(fig)


def plot_reliability(reliability: pd.DataFrame) -> None:
    if reliability.empty:
        return
    agg = (
        reliability.groupby(["horizon_min", "bin"], as_index=False)
        .apply(lambda g: pd.Series({
            "confidence": np.average(g["confidence"], weights=g["count"]),
            "observed_rate": np.average(g["observed_rate"], weights=g["count"]),
            "count": g["count"].sum(),
        }))
        .reset_index(drop=True)
    )
    fig, ax = plt.subplots(figsize=(5.8, 5.0))
    ax.plot([0, 1], [0, 1], ls="--", color="#444444", lw=1.2, label="理想校准")
    for horizon, sub in agg.groupby("horizon_min"):
        ax.plot(sub["confidence"], sub["observed_rate"], marker="o", lw=2, label=f"H={horizon} min")
    ax.set_xlabel("预测概率")
    ax.set_ylabel("实际发生率")
    ax.set_title("Calibrated GBDT 概率可靠性曲线")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "fig09_reliability_curve.png", bbox_inches="tight")
    plt.close(fig)


def plot_pr_curve(pr_curve: pd.DataFrame) -> None:
    if pr_curve.empty:
        return
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    recall_grid = np.linspace(0, 1, 201)
    for horizon, sub_h in pr_curve.groupby("horizon_min"):
        source_curves = []
        for _, sub in sub_h.groupby("source_id"):
            sub = sub.sort_values("recall")
            recall = sub["recall"].to_numpy(dtype=float)
            precision = sub["precision"].to_numpy(dtype=float)
            unique_recall, unique_idx = np.unique(recall, return_index=True)
            if len(unique_recall) < 2:
                continue
            interp = np.interp(recall_grid, unique_recall, precision[unique_idx])
            source_curves.append(interp)
            ax.plot(recall, precision, color="#BBBBBB", lw=0.8, alpha=0.25)
        if source_curves:
            mean_precision = np.vstack(source_curves).mean(axis=0)
            ax.plot(recall_grid, mean_precision, lw=2.4, label=f"H={horizon} min")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("高风险窗口预测 Precision-Recall 曲线（source 平均）")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "fig10_precision_recall_curve.png", bbox_inches="tight")
    plt.close(fig)


def plot_trigger_distribution(triggers: pd.DataFrame) -> None:
    if triggers.empty:
        return
    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    order = triggers["source_label"].value_counts().index.tolist()
    counts = triggers["source_label"].value_counts().reindex(order)
    ax.bar(counts.index, counts.values, color=PALETTE["risk"], alpha=0.82)
    ax.set_ylabel("触发窗口数")
    ax.set_title("H=60 提前预警触发窗口的 source 分布")
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig11_trigger_window_distribution.png", bbox_inches="tight")
    plt.close(fig)


def plot_feature_importance(models: dict[int, HorizonModels]) -> pd.DataFrame:
    fitted = models[MAIN_HORIZON]
    imp = pd.DataFrame(
        {
            "feature": fitted.feature_cols,
            "importance": fitted.event_model.feature_importances_,
        }
    ).sort_values("importance", ascending=False)
    top = imp.head(20).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.0, 6.4))
    ax.barh(top["feature"], top["importance"], color=PALETTE["gbdt"], alpha=0.85)
    ax.set_xlabel("LightGBM split importance")
    ax.set_title("H=60 风险窗口预测特征重要性")
    fig.tight_layout()
    fig.savefig(FIGURES / "fig12_feature_importance.png", bbox_inches="tight")
    plt.close(fig)
    return imp


def plot_ablation(ablation: pd.DataFrame) -> None:
    if ablation.empty:
        return
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    pivot = ablation.pivot(index="feature_set", columns="horizon_min", values="delta_pr_auc_vs_full").sort_index()
    x = np.arange(len(pivot))
    width = 0.35
    for i, horizon in enumerate(pivot.columns):
        ax.bar(x + (i - 0.5) * width, pivot[horizon], width=width, label=f"H={horizon} min")
    ax.axhline(0, color="#333333", lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels(pivot.index, rotation=25, ha="right")
    ax.set_ylabel("PR-AUC 相对完整模型变化")
    ax.set_title("特征组消融实验")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "fig13_ablation_results.png", bbox_inches="tight")
    plt.close(fig)


def plot_cross_region(cross_region: pd.DataFrame) -> None:
    if cross_region.empty:
        return
    fig, ax1 = plt.subplots(figsize=(7.2, 4.5))
    x = np.arange(len(cross_region))
    ax1.bar(x - 0.18, cross_region["pr_auc"], width=0.36, color=PALETTE["calibrated"], label="PR-AUC")
    ax1.bar(x + 0.18, cross_region["brier"], width=0.36, color=PALETTE["boundary"], label="Brier")
    ax1.set_xticks(x)
    ax1.set_xticklabels(cross_region["scenario"], rotation=20, ha="right")
    ax1.set_ylabel("指标值")
    ax1.set_title("H=60 跨区域泛化校准集检验")
    ax1.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "fig14_cross_region_generalization.png", bbox_inches="tight")
    plt.close(fig)


def write_outputs(
    target_summary: pd.DataFrame,
    metrics: pd.DataFrame,
    quantiles: pd.DataFrame,
    reliability: pd.DataFrame,
    pr_curve: pd.DataFrame,
    triggers: pd.DataFrame,
    predictions: pd.DataFrame,
    ablation: pd.DataFrame,
    cross_region: pd.DataFrame,
    feature_importance: pd.DataFrame,
    event_types: pd.DataFrame,
    sources: list[str],
) -> None:
    target_summary.to_csv(TABLES / "forecast_target_summary.csv", index=False, encoding="utf-8-sig")
    metrics.to_csv(TABLES / "model_comparison_by_horizon.csv", index=False, encoding="utf-8-sig")
    quantiles.to_csv(TABLES / "quantile_interval_metrics.csv", index=False, encoding="utf-8-sig")
    reliability.to_csv(TABLES / "reliability_curve_bins.csv", index=False, encoding="utf-8-sig")
    ablation.to_csv(TABLES / "ablation_results.csv", index=False, encoding="utf-8-sig")
    cross_region.to_csv(TABLES / "cross_region_generalization.csv", index=False, encoding="utf-8-sig")
    feature_importance.to_csv(TABLES / "feature_importance_h60.csv", index=False, encoding="utf-8-sig")
    event_types.to_csv(TABLES / "event_type_forecast_basis.csv", index=False, encoding="utf-8-sig")
    if not triggers.empty:
        triggers.sort_values("calibrated_start_probability", ascending=False).to_csv(
            PREDICTIONS / "high_risk_trigger_windows.csv", index=False, encoding="utf-8-sig"
        )
    if not predictions.empty:
        predictions.to_parquet(PREDICTIONS / "test_predictions_sample.parquet", index=False)
        predictions.to_csv(PREDICTIONS / "test_predictions_sample.csv", index=False, encoding="utf-8-sig")
    summary = {
        "sources": sources,
        "horizons_min": HORIZONS,
        "main_horizon_min": MAIN_HORIZON,
        "rows_by_split": target_summary.groupby("split")["rows"].sum().to_dict(),
        "outputs": {
            "tables": str(TABLES.relative_to(ROOT)),
            "figures": str(FIGURES.relative_to(ROOT)),
            "predictions": str(PREDICTIONS.relative_to(ROOT)),
        },
    }
    (OUT / "problem2_run_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Problem 2 probabilistic frequency-risk forecasting.")
    parser.add_argument("--max-sources", type=int, default=None, help="Use the top N core sources for smoke tests.")
    parser.add_argument("--max-train-neg-per-source", type=int, default=90_000)
    parser.add_argument("--max-cal-per-source", type=int, default=80_000)
    args = parser.parse_args()

    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=PerformanceWarning)
    setup_matplotlib()
    ensure_dirs()
    sources = select_core_sources(args.max_sources)
    feature_cols = base_feature_columns()
    (
        event_train,
        start_train,
        cal_frames,
        q_train,
        target_summary,
        baseline_maps,
    ) = collect_training_data(sources, args.max_train_neg_per_source, args.max_cal_per_source)
    models = train_models(event_train, start_train, cal_frames, q_train, feature_cols)
    metrics, quantiles, reliability, pr_curve, triggers, predictions = evaluate_models(sources, models, baseline_maps)
    ablation = run_ablation(event_train, cal_frames, feature_cols)
    cross_region = run_cross_region(event_train, cal_frames, feature_cols)
    feature_importance = plot_feature_importance(models)
    event_types = summarize_event_types(sources)

    plot_model_comparison(metrics)
    plot_reliability(reliability)
    plot_pr_curve(pr_curve)
    plot_trigger_distribution(triggers)
    plot_ablation(ablation)
    plot_cross_region(cross_region)
    write_outputs(
        target_summary,
        metrics,
        quantiles,
        reliability,
        pr_curve,
        triggers,
        predictions,
        ablation,
        cross_region,
        feature_importance,
        event_types,
        sources,
    )
    print(f"[problem2] Done. Outputs written to {OUT}")


if __name__ == "__main__":
    main()
