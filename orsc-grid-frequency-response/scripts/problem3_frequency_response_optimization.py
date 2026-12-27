from __future__ import annotations

import argparse
import json
import math
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import osqp
import pandas as pd
from scipy import sparse


ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
PARTS = PROCESSED / "frequency_1min_parts"
P1 = ROOT / "results" / "problem1"
P2 = ROOT / "results" / "problem2"
OUT = ROOT / "results" / "problem3"
TABLES = OUT / "tables"
TRAJECTORIES = OUT / "trajectories"
FIGURES = OUT / "figures"

HORIZON = 60
DT_MIN = 1.0
DT_SEC = 60.0
RISK_CAP = 3.0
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


@dataclass(frozen=True)
class StorageParams:
    pmax_dis: float = 1.0
    pmax_ch: float = 1.0
    rmax: float = 0.35
    ecap: float = 30.0
    soc_min: float = 0.15
    soc_max: float = 0.85
    soc_ref: float = 0.50
    eta_dis: float = 0.94
    eta_ch: float = 0.94
    terminal_eps: float = 3.0
    b_response: float = 14.0
    delay_min: int = 1

    @property
    def emin(self) -> float:
        return self.ecap * self.soc_min

    @property
    def emax(self) -> float:
        return self.ecap * self.soc_max

    @property
    def eref(self) -> float:
        return self.ecap * self.soc_ref


def ensure_dirs() -> None:
    for path in [OUT, TABLES, TRAJECTORIES, FIGURES]:
        path.mkdir(parents=True, exist_ok=True)


def read_part_index(sources: list[str]) -> pd.DataFrame:
    index = pd.read_csv(PROCESSED / "frequency_1min_part_index.csv")
    index = index[index["source_id"].isin(sources)].copy()
    index["parquet_path"] = index["parquet_path"].map(lambda value: PROCESSED / str(value))
    return index.sort_values(["source_id", "start_timestamp", "part_no"])


def read_source_frame(part_index: pd.DataFrame, source_id: str) -> pd.DataFrame:
    paths = part_index.loc[part_index["source_id"] == source_id, "parquet_path"].tolist()
    frames = [pd.read_parquet(path, columns=FREQUENCY_COLUMNS) for path in paths]
    df = pd.concat(frames, ignore_index=True)
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["timestamp", "frequency_deviation_mean_mhz"])
    df = df.sort_values("timestamp")
    if df["timestamp"].duplicated().any():
        agg = {
            "frequency_deviation_mean_mhz": "mean",
            "frequency_range_mhz": "max",
            "source_id": "first",
            "provider": "first",
            "country": "first",
            "synchronous_area": "first",
            "nominal_hz": "first",
            "original_resolution": "first",
            "sample_count": "sum",
        }
        df = df.groupby("timestamp", as_index=False, sort=True).agg(agg)
    return df.reset_index(drop=True)


def short_source(source_id: str) -> str:
    return SOURCE_LABELS.get(source_id, source_id)


def clip_ratio(value: np.ndarray | pd.Series, denom: float) -> np.ndarray:
    denom = float(denom) if np.isfinite(denom) and denom > 1e-9 else 1.0
    return np.minimum(np.asarray(value, dtype=float) / denom, RISK_CAP)


def compute_control_risk(x: np.ndarray, thresholds: pd.Series) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    r = np.diff(x, prepend=x[0]) / DT_SEC
    rolling_std = pd.Series(x).rolling(15, min_periods=3).std().fillna(0.0).to_numpy()
    duration = (
        pd.Series(np.abs(x) > float(thresholds["abs_x_mhz_q0990"]))
        .rolling(15, min_periods=1)
        .mean()
        .to_numpy()
    )
    z_x = clip_ratio(np.abs(x), thresholds["abs_x_mhz_q0990"])
    z_r = clip_ratio(np.abs(r), thresholds["abs_rocof_mhz_per_s_q0990"])
    z_sigma = clip_ratio(rolling_std, thresholds["rolling_std_60min_mhz_q0990"])
    return 0.30 * z_x + 0.30 * z_r + 0.20 * z_sigma + 0.20 * duration


def estimate_ar1(frame: pd.DataFrame) -> float:
    x = frame["frequency_deviation_mean_mhz"].to_numpy(dtype=float)
    if len(x) > 300_000:
        x = x[:300_000]
    x0 = x[:-1]
    x1 = x[1:]
    mask = np.isfinite(x0) & np.isfinite(x1)
    denom = np.dot(x0[mask], x0[mask])
    if denom <= 1e-9:
        return 0.90
    a = float(np.dot(x0[mask], x1[mask]) / denom)
    return float(np.clip(a, 0.55, 0.985))


def load_core_trajectories(max_events: int | None = None) -> tuple[pd.DataFrame, dict[str, float]]:
    core = pd.read_csv(P1 / "events" / "core_event_scenarios.csv")
    core["start_timestamp"] = pd.to_datetime(core["start_timestamp"])
    core["pre_window_start"] = pd.to_datetime(core["pre_window_start"])
    core = core[core["source_id"].isin(SOURCE_LABELS)].copy()
    core = core.sort_values(["max_risk_index", "max_abs_deviation_mhz"], ascending=False)
    if max_events is not None:
        core = core.head(max_events).copy()

    thresholds = pd.read_csv(P1 / "tables" / "thresholds_by_source.csv").set_index("source_id")
    part_index = read_part_index(sorted(core["source_id"].unique()))
    rows: list[dict[str, object]] = []
    ar_by_source: dict[str, float] = {}

    for source_id, events in core.groupby("source_id", sort=False):
        frame = read_source_frame(part_index, source_id)
        ar_by_source[source_id] = estimate_ar1(frame)
        frame = frame[["timestamp", "frequency_deviation_mean_mhz", "frequency_range_mhz"]].copy()
        frame = frame.set_index("timestamp").sort_index()
        thr = thresholds.loc[source_id]

        for event in events.itertuples(index=False):
            window_start = event.pre_window_start
            times = pd.date_range(window_start, periods=HORIZON + 1, freq="min")
            window = frame.reindex(times)
            missing_rate = float(window["frequency_deviation_mean_mhz"].isna().mean())
            if missing_rate > 0.20:
                continue
            x = (
                window["frequency_deviation_mean_mhz"]
                .interpolate(limit_direction="both")
                .ffill()
                .bfill()
                .to_numpy(dtype=float)
            )
            if not np.isfinite(x).all():
                continue
            risk = compute_control_risk(x, thr)
            peak_idx = int(np.argmax(np.abs(x)))
            dominant_sign = int(np.sign(x[peak_idx]))
            if dominant_sign == 0:
                dominant_sign = 1
            start_offset = int(round((event.start_timestamp - window_start).total_seconds() / 60.0))
            start_offset = int(np.clip(start_offset, 0, HORIZON))
            row: dict[str, object] = {
                "event_id": event.event_id,
                "source_id": event.source_id,
                "source_label": short_source(event.source_id),
                "event_type": event.event_type,
                "synchronous_area": event.synchronous_area,
                "start_timestamp": event.start_timestamp,
                "window_start": window_start,
                "start_offset_min": start_offset,
                "max_risk_index_problem1": float(event.max_risk_index),
                "max_abs_deviation_mhz_problem1": float(event.max_abs_deviation_mhz),
                "boundary_flag": int(event.boundary_flag),
                "quality_issue_ratio": float(event.quality_issue_ratio),
                "ar1_a": ar_by_source[source_id],
                "theta_x_995": float(thr["abs_x_mhz_q0995"]),
                "theta_r_995": float(thr["abs_rocof_mhz_per_s_q0995"]),
                "theta_ri_995": float(thr["risk_index_q0995"]),
                "baseline_jri": float(np.sum(risk)),
                "peak_minute": peak_idx,
                "dominant_sign": dominant_sign,
            }
            for h, value in enumerate(x):
                row[f"x_{h:02d}"] = float(value)
            rows.append(row)

    traj = pd.DataFrame(rows)
    traj = traj.sort_values(["max_risk_index_problem1", "baseline_jri"], ascending=False).reset_index(drop=True)
    traj.to_csv(TRAJECTORIES / "core_event_trajectories_h60.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(
        [{"source_id": key, "source_label": short_source(key), "ar1_a": value} for key, value in ar_by_source.items()]
    ).to_csv(TABLES / "source_incremental_response_parameters.csv", index=False, encoding="utf-8-sig")
    return traj, ar_by_source


def build_g_matrix(a: float, b: float, delay: int) -> np.ndarray:
    g = np.zeros((HORIZON + 1, HORIZON), dtype=float)
    for h in range(1, HORIZON + 1):
        max_k = h - 1 - delay
        if max_k < 0:
            continue
        for k in range(max_k + 1):
            g[h, k] = b * (a ** (h - 1 - delay - k))
    return g


class ScenarioMPCSolver:
    """Direct sparse QP implementation for the signed-power MPC subproblem.

    The manuscript states the full p+/p- formulation. For batch simulation we use
    the equivalent signed-power relaxation with conservative cumulative-energy
    constraints, which is much faster and remains convex.
    """

    def __init__(self, scenario_count: int):
        self.scenario_count = scenario_count

    def solve(
        self,
        x_base: np.ndarray,
        weights: np.ndarray,
        a: float,
        params: StorageParams,
        theta_x: float,
        theta_r: float,
        control_start: int = 0,
    ) -> tuple[np.ndarray, np.ndarray, str]:
        h = HORIZON
        x_base = np.asarray(x_base, dtype=float)
        weights = np.asarray(weights, dtype=float)
        if x_base.shape != (self.scenario_count, HORIZON + 1):
            raise ValueError(f"x_base shape {x_base.shape} does not match scenario_count={self.scenario_count}")
        weights = weights / max(weights.sum(), 1e-12)
        g = build_g_matrix(a, params.b_response, params.delay_min)

        d = np.zeros((h, h + 1), dtype=float)
        for k in range(h):
            d[k, k] = -1.0 / DT_SEC
            d[k, k + 1] = 1.0 / DT_SEC
        rg = d @ g
        r_base = x_base @ d.T

        weighted_x = weights @ x_base
        weighted_r = weights @ r_base
        inv_x2 = 1.0 / max(theta_x, 1e-6) ** 2
        inv_r2 = 1.0 / max(theta_r, 1e-6) ** 2

        p_mat = 2.0 * (0.75 * inv_x2 * (g.T @ g) + 0.25 * inv_r2 * (rg.T @ rg))
        q_vec = 2.0 * (0.75 * inv_x2 * (g.T @ weighted_x) + 0.25 * inv_r2 * (rg.T @ weighted_r))

        tail_count = max(1, int(math.ceil(0.20 * self.scenario_count)))
        tail_idx = np.argsort(np.max(np.abs(x_base), axis=1) - theta_x)[-tail_count:]
        tail_w = np.ones(tail_count, dtype=float) / tail_count
        tail_x = tail_w @ x_base[tail_idx, :]
        tail_r = tail_w @ r_base[tail_idx, :]
        p_mat += 2.0 * 0.60 * (inv_x2 * (g.T @ g) + 0.25 * inv_r2 * (rg.T @ rg))
        q_vec += 2.0 * 0.60 * (inv_x2 * (g.T @ tail_x) + 0.25 * inv_r2 * (rg.T @ tail_r))

        eye = np.eye(h)
        ramp = np.eye(h)
        for k in range(1, h):
            ramp[k, k - 1] = -1.0
        cumsum = np.tril(np.ones((h, h), dtype=float))
        p_mat += 2.0 * 0.035 * eye
        p_mat += 2.0 * 0.030 * (ramp.T @ ramp)
        p_mat += 2.0 * 0.020 * ((cumsum / max(params.ecap, 1e-6)).T @ (cumsum / max(params.ecap, 1e-6)))
        p_mat += 2.0 * 1.20 * np.ones((h, h), dtype=float) / max(params.ecap, 1e-6) ** 2

        p_sparse = sparse.csc_matrix((p_mat + p_mat.T) / 2.0 + 1e-7 * np.eye(h))
        q_vec = np.asarray(q_vec, dtype=float)

        u_lower = np.full(h, -params.pmax_ch, dtype=float)
        u_upper = np.full(h, params.pmax_dis, dtype=float)
        start = int(np.clip(control_start, 0, h))
        u_lower[:start] = 0.0
        u_upper[:start] = 0.0

        a_mat = sparse.vstack(
            [
                sparse.eye(h, format="csc"),
                sparse.csc_matrix(ramp),
                sparse.csc_matrix(cumsum),
            ],
            format="csc",
        )
        lower = np.concatenate(
            [
                u_lower,
                np.full(h, -params.rmax),
                np.full(h, params.eref - params.emax),
            ]
        )
        upper = np.concatenate(
            [
                u_upper,
                np.full(h, params.rmax),
                np.full(h, params.eref - params.emin),
            ]
        )

        solver = osqp.OSQP()
        try:
            solver.setup(P=p_sparse, q=q_vec, A=a_mat, l=lower, u=upper, verbose=False, eps_abs=1e-4, eps_rel=1e-4)
            result = solver.solve()
        except Exception as exc:  # noqa: BLE001
            return np.zeros(HORIZON), np.full(HORIZON + 1, params.eref), f"error:{type(exc).__name__}"
        status = str(result.info.status)
        if result.x is None or "solved" not in status.lower():
            return np.zeros(HORIZON), np.full(HORIZON + 1, params.eref), status
        u = np.asarray(result.x, dtype=float)
        energy = params.eref - np.concatenate([[0.0], np.cumsum(u)])
        return u, energy, status


def select_scenarios(
    event: pd.Series,
    library: pd.DataFrame,
    scenario_count: int,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    x_cols = [f"x_{h:02d}" for h in range(HORIZON + 1)]
    candidates = library[library["event_id"] != event["event_id"]].copy()
    if candidates.empty:
        candidates = library.copy()
    severity_scale = max(float(library["max_risk_index_problem1"].std()), 0.05)
    hour = pd.Timestamp(event["start_timestamp"]).hour + pd.Timestamp(event["start_timestamp"]).minute / 60.0
    cand_hour = pd.to_datetime(candidates["start_timestamp"]).dt.hour + pd.to_datetime(candidates["start_timestamp"]).dt.minute / 60.0
    hour_dist = np.minimum(np.abs(cand_hour - hour), 24.0 - np.abs(cand_hour - hour)) / 12.0
    score = (
        1.15 * (candidates["source_id"] == event["source_id"]).astype(float)
        + 1.25 * (candidates["event_type"] == event["event_type"]).astype(float)
        + 1.40 * (candidates["dominant_sign"] == event["dominant_sign"]).astype(float)
        + 0.35 * (candidates["boundary_flag"] == event["boundary_flag"]).astype(float)
        - 0.75 * np.abs(candidates["max_risk_index_problem1"] - event["max_risk_index_problem1"]) / severity_scale
        - 0.25 * hour_dist
    )
    candidates = candidates.assign(_score=score)
    chosen = candidates.sort_values("_score", ascending=False).head(scenario_count).copy()
    if len(chosen) < scenario_count:
        reps = chosen.sample(scenario_count - len(chosen), replace=True, random_state=20250611)
        chosen = pd.concat([chosen, reps], ignore_index=True)
    raw = np.exp(chosen["_score"].to_numpy(dtype=float) - float(chosen["_score"].max()))
    weights = raw / max(raw.sum(), 1e-12)
    x0 = float(event["x_00"])
    x_selected = chosen[x_cols].to_numpy(dtype=float)
    x_selected = x0 + (x_selected - x_selected[:, [0]])
    return x_selected, weights, chosen["event_id"].tolist()


def apply_sequence(
    x_base: np.ndarray,
    u: np.ndarray,
    a: float,
    params: StorageParams,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    u = np.asarray(u, dtype=float).copy()
    p_plus = np.maximum(u, 0.0)
    p_minus = np.maximum(-u, 0.0)
    energy = np.zeros(HORIZON + 1, dtype=float)
    energy[0] = params.eref
    realized_u = np.zeros(HORIZON, dtype=float)
    delta = np.zeros(HORIZON + 1, dtype=float)

    for h in range(HORIZON):
        candidate = float(np.clip(u[h], -params.pmax_ch, params.pmax_dis))
        prev = 0.0 if h == 0 else realized_u[h - 1]
        candidate = float(np.clip(candidate, prev - params.rmax, prev + params.rmax))
        if candidate >= 0:
            max_dis = max((energy[h] - params.emin) * params.eta_dis, 0.0)
            candidate = min(candidate, max_dis)
        else:
            max_ch = max((params.emax - energy[h]) / params.eta_ch, 0.0)
            candidate = max(candidate, -max_ch)
        realized_u[h] = candidate
        p_plus[h] = max(candidate, 0.0)
        p_minus[h] = max(-candidate, 0.0)
        energy[h + 1] = energy[h] - p_plus[h] / params.eta_dis + params.eta_ch * p_minus[h]
        delayed_idx = h - params.delay_min
        applied = realized_u[delayed_idx] if delayed_idx >= 0 else 0.0
        delta[h + 1] = a * delta[h] + params.b_response * applied
    return np.asarray(x_base, dtype=float) + delta, realized_u, energy, delta


def simulate_feedback(
    x_base: np.ndarray,
    a: float,
    params: StorageParams,
    theta_db: float,
    policy: str,
    control_start: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    energy = np.zeros(HORIZON + 1, dtype=float)
    energy[0] = params.eref
    delta = np.zeros(HORIZON + 1, dtype=float)
    u = np.zeros(HORIZON, dtype=float)
    integral = 0.0
    theta_scale = max(theta_db * 2.0, 1.0)

    for h in range(HORIZON):
        x_now = float(x_base[h] + delta[h])
        active = h >= control_start
        if not active or policy == "No control":
            raw = 0.0
        elif policy in {"Deadband droop", "Forecast-triggered droop"}:
            raw = 0.0 if abs(x_now) <= theta_db else -0.95 * x_now / theta_scale
        elif policy == "PI":
            integral += x_now
            raw = -0.70 * x_now / theta_scale - 0.035 * integral / theta_scale
        elif policy == "Leaky integral":
            integral = 0.92 * integral + x_now
            raw = -0.72 * x_now / theta_scale - 0.045 * integral / theta_scale
        else:
            raw = 0.0

        prev = 0.0 if h == 0 else u[h - 1]
        candidate = float(np.clip(raw, -params.pmax_ch, params.pmax_dis))
        candidate = float(np.clip(candidate, prev - params.rmax, prev + params.rmax))
        if candidate >= 0:
            max_dis = max((energy[h] - params.emin) * params.eta_dis, 0.0)
            candidate = min(candidate, max_dis)
        else:
            max_ch = max((params.emax - energy[h]) / params.eta_ch, 0.0)
            candidate = max(candidate, -max_ch)
        u[h] = candidate
        energy[h + 1] = energy[h] - max(candidate, 0.0) / params.eta_dis + params.eta_ch * max(-candidate, 0.0)
        delayed_idx = h - params.delay_min
        applied = u[delayed_idx] if delayed_idx >= 0 else 0.0
        delta[h + 1] = a * delta[h] + params.b_response * applied
    return np.asarray(x_base, dtype=float) + delta, u, energy


def metric_row(
    event: pd.Series,
    controller: str,
    x_ctrl: np.ndarray,
    u: np.ndarray,
    energy: np.ndarray,
    thresholds: pd.DataFrame,
    params: StorageParams,
    solve_status: str = "",
    scenario_ids: list[str] | None = None,
) -> dict[str, object]:
    thr = thresholds.loc[event["source_id"]]
    risk = compute_control_risk(x_ctrl, thr)
    r = np.diff(x_ctrl, prepend=x_ctrl[0]) / DT_SEC
    ethr = np.abs(x_ctrl) > float(thr["abs_x_mhz_q0995"])
    row = {
        "event_id": event["event_id"],
        "source_id": event["source_id"],
        "source_label": event["source_label"],
        "event_type": event["event_type"],
        "controller": controller,
        "max_abs_deviation_mhz": float(np.max(np.abs(x_ctrl))),
        "max_abs_rocof_mhz_per_s": float(np.max(np.abs(r))),
        "violation_minutes": float(np.sum(ethr) * DT_MIN),
        "violation_area_mhz_min": float(np.sum(np.maximum(np.abs(x_ctrl) - float(thr["abs_x_mhz_q0995"]), 0.0)) * DT_MIN),
        "risk_integral": float(np.sum(risk) * DT_MIN),
        "tail_ri_q999": float(np.quantile(risk, 0.999)),
        "energy_throughput": float(np.sum(np.abs(u)) * DT_MIN),
        "control_total_variation": float(np.sum(np.abs(np.diff(u, prepend=0.0)))),
        "action_minutes": float(np.sum(np.abs(u) > 0.02)),
        "soc_min_margin": float(np.min(energy - params.emin)),
        "terminal_soc_deviation": float(abs(energy[-1] - params.eref)),
        "solve_status": solve_status,
        "scenario_ids": ";".join(scenario_ids or []),
    }
    return row


def summarize_metrics(metrics: pd.DataFrame) -> pd.DataFrame:
    base = metrics[metrics["controller"] == "No control"][["event_id", "risk_integral", "violation_minutes", "violation_area_mhz_min"]]
    base = base.rename(
        columns={
            "risk_integral": "base_risk_integral",
            "violation_minutes": "base_violation_minutes",
            "violation_area_mhz_min": "base_violation_area_mhz_min",
        }
    )
    merged = metrics.merge(base, on="event_id", how="left")
    merged["risk_reduction_rate"] = (merged["base_risk_integral"] - merged["risk_integral"]) / merged[
        "base_risk_integral"
    ].replace(0.0, np.nan)
    merged["violation_time_reduction_rate"] = (
        merged["base_violation_minutes"] - merged["violation_minutes"]
    ) / merged["base_violation_minutes"].replace(0.0, np.nan)
    merged["violation_area_reduction_rate"] = (
        merged["base_violation_area_mhz_min"] - merged["violation_area_mhz_min"]
    ) / merged["base_violation_area_mhz_min"].replace(0.0, np.nan)
    merged["risk_reduction_per_energy"] = (merged["base_risk_integral"] - merged["risk_integral"]) / merged[
        "energy_throughput"
    ].replace(0.0, np.nan)

    rows = []
    for controller, group in merged.groupby("controller", sort=False):
        rows.append(
            {
                "controller": controller,
                "events": int(group["event_id"].nunique()),
                "mean_risk_integral": float(group["risk_integral"].mean()),
                "median_risk_integral": float(group["risk_integral"].median()),
                "p95_risk_integral": float(group["risk_integral"].quantile(0.95)),
                "mean_risk_reduction_rate": float(group["risk_reduction_rate"].mean(skipna=True)),
                "median_risk_reduction_rate": float(group["risk_reduction_rate"].median(skipna=True)),
                "mean_violation_minutes": float(group["violation_minutes"].mean()),
                "mean_violation_area_mhz_min": float(group["violation_area_mhz_min"].mean()),
                "mean_violation_time_reduction_rate": float(group["violation_time_reduction_rate"].mean(skipna=True)),
                "mean_energy_throughput": float(group["energy_throughput"].mean()),
                "mean_control_total_variation": float(group["control_total_variation"].mean()),
                "mean_action_minutes": float(group["action_minutes"].mean()),
                "mean_soc_min_margin": float(group["soc_min_margin"].mean()),
                "mean_terminal_soc_deviation": float(group["terminal_soc_deviation"].mean()),
                "mean_risk_reduction_per_energy": float(group["risk_reduction_per_energy"].mean(skipna=True)),
            }
        )
    return pd.DataFrame(rows)


def trigger_offsets(events: pd.DataFrame) -> pd.DataFrame:
    triggers = pd.read_csv(P2 / "predictions" / "high_risk_trigger_windows.csv")
    triggers["timestamp"] = pd.to_datetime(triggers["timestamp"])
    rows = []
    for event in events.itertuples(index=False):
        start = pd.Timestamp(event.start_timestamp)
        window_start = pd.Timestamp(event.window_start)
        sub = triggers[
            (triggers["source_id"] == event.source_id)
            & (triggers["timestamp"] >= start - pd.Timedelta(minutes=60))
            & (triggers["timestamp"] <= start)
        ]
        if sub.empty:
            matched = False
            trig_time = pd.NaT
            lead = np.nan
            offset = int(event.start_offset_min)
            prob = np.nan
        else:
            matched = True
            first = sub.sort_values("timestamp").iloc[0]
            trig_time = first["timestamp"]
            lead = float((start - trig_time).total_seconds() / 60.0)
            offset = int(np.clip(round((trig_time - window_start).total_seconds() / 60.0), 0, HORIZON))
            prob = float(first["calibrated_start_probability"])
        rows.append(
            {
                "event_id": event.event_id,
                "forecast_matched": matched,
                "trigger_timestamp": trig_time,
                "forecast_lead_min": lead,
                "forecast_control_start_offset": offset,
                "reactive_control_start_offset": int(event.start_offset_min),
                "calibrated_start_probability": prob,
            }
        )
    return pd.DataFrame(rows)


def run_main_experiment(events: pd.DataFrame, scenario_count: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    thresholds = pd.read_csv(P1 / "tables" / "thresholds_by_source.csv").set_index("source_id")
    params = StorageParams()
    solver = ScenarioMPCSolver(scenario_count)
    trigger_table = trigger_offsets(events)
    trigger_map = trigger_table.set_index("event_id")
    x_cols = [f"x_{h:02d}" for h in range(HORIZON + 1)]
    metric_rows = []
    trajectory_rows = []

    for idx, event in events.iterrows():
        x_base = event[x_cols].to_numpy(dtype=float)
        a = float(event["ar1_a"])
        theta_db = 0.45 * float(thresholds.loc[event["source_id"], "abs_x_mhz_q0995"])

        controllers: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, str, list[str]]] = []
        x_no = x_base.copy()
        controllers.append(("No control", x_no, np.zeros(HORIZON), np.full(HORIZON + 1, params.eref), "", []))
        for name in ["Deadband droop", "PI", "Leaky integral"]:
            x_ctrl, u, e = simulate_feedback(x_base, a, params, theta_db, name, control_start=int(event["start_offset_min"]))
            controllers.append((name, x_ctrl, u, e, "", []))

        tinfo = trigger_map.loc[event["event_id"]]
        f_start = int(tinfo["forecast_control_start_offset"]) if bool(tinfo["forecast_matched"]) else 0
        x_fd, u_fd, e_fd = simulate_feedback(
            x_base, a, params, theta_db, "Forecast-triggered droop", control_start=f_start
        )
        controllers.append(("Forecast-triggered droop", x_fd, u_fd, e_fd, "", []))

        x_scen, weights, chosen_ids = select_scenarios(event, events, scenario_count)
        u_mpc, e_plan, status = solver.solve(
            x_scen,
            weights,
            a,
            params,
            theta_x=float(thresholds.loc[event["source_id"], "abs_x_mhz_q0995"]),
            theta_r=float(thresholds.loc[event["source_id"], "abs_rocof_mhz_per_s_q0995"]),
            control_start=f_start,
        )
        x_mpc, u_mpc_real, e_mpc, _ = apply_sequence(x_base, u_mpc, a, params)
        controllers.append(("Forecast-triggered Scenario MPC", x_mpc, u_mpc_real, e_mpc, status, chosen_ids))

        if idx < 15:
            print(f"[problem3] event {idx + 1}/{len(events)} {event['event_id']} mpc={status}")

        for controller, x_ctrl, u, e, status_text, scenario_ids in controllers:
            metric_rows.append(metric_row(event, controller, x_ctrl, u, e, thresholds, params, status_text, scenario_ids))

        if idx == 0:
            for controller, x_ctrl, u, e, _, _ in controllers:
                risk = compute_control_risk(x_ctrl, thresholds.loc[event["source_id"]])
                for h in range(HORIZON + 1):
                    trajectory_rows.append(
                        {
                            "event_id": event["event_id"],
                            "source_label": event["source_label"],
                            "event_type": event["event_type"],
                            "minute": h,
                            "controller": controller,
                            "frequency_deviation_mhz": float(x_ctrl[h]),
                            "control_power_pu": float(u[h]) if h < HORIZON else np.nan,
                            "soc_pu": float(e[h] / params.ecap),
                            "risk_index_cf": float(risk[h]),
                            "event_start_offset_min": int(event["start_offset_min"]),
                        }
                    )

    metrics = pd.DataFrame(metric_rows)
    representative = pd.DataFrame(trajectory_rows)
    return metrics, representative


def run_trigger_contribution(events: pd.DataFrame, scenario_count: int, max_events: int) -> pd.DataFrame:
    thresholds = pd.read_csv(P1 / "tables" / "thresholds_by_source.csv").set_index("source_id")
    params = StorageParams()
    solver = ScenarioMPCSolver(scenario_count)
    trigger_table = trigger_offsets(events)
    matched_ids = trigger_table.loc[trigger_table["forecast_matched"], "event_id"].tolist()
    subset = events[events["event_id"].isin(matched_ids)].head(max_events).copy()
    rows = []
    x_cols = [f"x_{h:02d}" for h in range(HORIZON + 1)]
    trig = trigger_table.set_index("event_id")
    for _, event in subset.iterrows():
        x_base = event[x_cols].to_numpy(dtype=float)
        a = float(event["ar1_a"])
        x_scen, weights, chosen = select_scenarios(event, events, scenario_count)
        starts = {
            "Reactive Scenario MPC": int(event["start_offset_min"]),
            "Forecast-triggered Scenario MPC": int(trig.loc[event["event_id"], "forecast_control_start_offset"]),
        }
        for controller, start in starts.items():
            p = params
            u, _, status = solver.solve(
                x_scen,
                weights,
                a,
                p,
                theta_x=float(thresholds.loc[event["source_id"], "abs_x_mhz_q0995"]),
                theta_r=float(thresholds.loc[event["source_id"], "abs_rocof_mhz_per_s_q0995"]),
                control_start=start,
            )
            x_ctrl, u_real, e, _ = apply_sequence(x_base, u, a, p)
            m = metric_row(event, controller, x_ctrl, u_real, e, thresholds, p, status, chosen)
            m["control_start_offset"] = start
            m["forecast_lead_min"] = float(trig.loc[event["event_id"], "forecast_lead_min"])
            rows.append(m)
    return pd.DataFrame(rows)


def sensitivity_subset(events: pd.DataFrame, max_events: int) -> pd.DataFrame:
    per_type = []
    n_type = max(1, max_events // max(events["event_type"].nunique(), 1))
    for _, group in events.groupby("event_type", sort=False):
        per_type.append(group.sort_values("max_risk_index_problem1", ascending=False).head(n_type))
    subset = pd.concat(per_type, ignore_index=True).drop_duplicates("event_id").head(max_events)
    if len(subset) < max_events:
        extra = events[~events["event_id"].isin(subset["event_id"])].head(max_events - len(subset))
        subset = pd.concat([subset, extra], ignore_index=True)
    return subset.reset_index(drop=True)


def run_capacity_sensitivity(events: pd.DataFrame, scenario_count: int, max_events: int) -> pd.DataFrame:
    thresholds = pd.read_csv(P1 / "tables" / "thresholds_by_source.csv").set_index("source_id")
    subset = sensitivity_subset(events, max_events)
    solver = ScenarioMPCSolver(scenario_count)
    x_cols = [f"x_{h:02d}" for h in range(HORIZON + 1)]
    rows = []
    for p_scale in [0.25, 0.50, 1.00, 2.00]:
        params = StorageParams(pmax_dis=p_scale, pmax_ch=p_scale, rmax=0.35 * p_scale, ecap=30.0 * p_scale)
        for _, event in subset.iterrows():
            x_base = event[x_cols].to_numpy(dtype=float)
            x_scen, weights, chosen = select_scenarios(event, events, scenario_count)
            u, _, status = solver.solve(
                x_scen,
                weights,
                float(event["ar1_a"]),
                params,
                theta_x=float(thresholds.loc[event["source_id"], "abs_x_mhz_q0995"]),
                theta_r=float(thresholds.loc[event["source_id"], "abs_rocof_mhz_per_s_q0995"]),
                control_start=0,
            )
            x_ctrl, u_real, e, _ = apply_sequence(x_base, u, float(event["ar1_a"]), params)
            row = metric_row(event, "Scenario MPC", x_ctrl, u_real, e, thresholds, params, status, chosen)
            row["pmax_scale"] = p_scale
            rows.append(row)
    metrics = pd.DataFrame(rows)
    base = pd.DataFrame(
        [
            metric_row(
                event,
                "No control",
                event[x_cols].to_numpy(dtype=float),
                np.zeros(HORIZON),
                np.full(HORIZON + 1, StorageParams().eref),
                thresholds,
                StorageParams(),
            )
            for _, event in subset.iterrows()
        ]
    )[["event_id", "risk_integral", "violation_minutes"]].rename(
        columns={"risk_integral": "base_risk_integral", "violation_minutes": "base_violation_minutes"}
    )
    metrics = metrics.merge(base, on="event_id", how="left")
    metrics["risk_reduction_rate"] = (metrics["base_risk_integral"] - metrics["risk_integral"]) / metrics[
        "base_risk_integral"
    ].replace(0.0, np.nan)
    metrics["violation_time_reduction_rate"] = (
        metrics["base_violation_minutes"] - metrics["violation_minutes"]
    ) / metrics["base_violation_minutes"].replace(0.0, np.nan)
    return (
        metrics.groupby("pmax_scale", as_index=False)
        .agg(
            events=("event_id", "nunique"),
            mean_risk_reduction_rate=("risk_reduction_rate", "mean"),
            median_risk_reduction_rate=("risk_reduction_rate", "median"),
            mean_violation_time_reduction_rate=("violation_time_reduction_rate", "mean"),
            mean_energy_throughput=("energy_throughput", "mean"),
            mean_terminal_soc_deviation=("terminal_soc_deviation", "mean"),
        )
        .sort_values("pmax_scale")
    )


def run_delay_sensitivity(events: pd.DataFrame, scenario_count: int, max_events: int) -> pd.DataFrame:
    thresholds = pd.read_csv(P1 / "tables" / "thresholds_by_source.csv").set_index("source_id")
    subset = sensitivity_subset(events, max_events)
    solver = ScenarioMPCSolver(scenario_count)
    x_cols = [f"x_{h:02d}" for h in range(HORIZON + 1)]
    rows = []
    for delay in [0, 1, 2, 5]:
        for b_value, label in [(8.0, "weak"), (14.0, "mid"), (22.0, "strong")]:
            params = StorageParams(delay_min=delay, b_response=b_value)
            for _, event in subset.iterrows():
                x_base = event[x_cols].to_numpy(dtype=float)
                x_scen, weights, chosen = select_scenarios(event, events, scenario_count)
                u, _, status = solver.solve(
                    x_scen,
                    weights,
                    float(event["ar1_a"]),
                    params,
                    theta_x=float(thresholds.loc[event["source_id"], "abs_x_mhz_q0995"]),
                    theta_r=float(thresholds.loc[event["source_id"], "abs_rocof_mhz_per_s_q0995"]),
                    control_start=0,
                )
                x_ctrl, u_real, e, _ = apply_sequence(x_base, u, float(event["ar1_a"]), params)
                row = metric_row(event, "Scenario MPC", x_ctrl, u_real, e, thresholds, params, status, chosen)
                row["delay_min"] = delay
                row["sensitivity_label"] = label
                row["b_response_mhz_per_pu_min"] = b_value
                rows.append(row)
    metrics = pd.DataFrame(rows)
    base = pd.DataFrame(
        [
            metric_row(
                event,
                "No control",
                event[x_cols].to_numpy(dtype=float),
                np.zeros(HORIZON),
                np.full(HORIZON + 1, StorageParams().eref),
                thresholds,
                StorageParams(),
            )
            for _, event in subset.iterrows()
        ]
    )[["event_id", "risk_integral", "violation_minutes"]].rename(
        columns={"risk_integral": "base_risk_integral", "violation_minutes": "base_violation_minutes"}
    )
    metrics = metrics.merge(base, on="event_id", how="left")
    metrics["risk_reduction_rate"] = (metrics["base_risk_integral"] - metrics["risk_integral"]) / metrics[
        "base_risk_integral"
    ].replace(0.0, np.nan)
    metrics["violation_time_reduction_rate"] = (
        metrics["base_violation_minutes"] - metrics["violation_minutes"]
    ) / metrics["base_violation_minutes"].replace(0.0, np.nan)
    return (
        metrics.groupby(["delay_min", "sensitivity_label", "b_response_mhz_per_pu_min"], as_index=False)
        .agg(
            events=("event_id", "nunique"),
            mean_risk_reduction_rate=("risk_reduction_rate", "mean"),
            mean_violation_time_reduction_rate=("violation_time_reduction_rate", "mean"),
            mean_max_abs_rocof_mhz_per_s=("max_abs_rocof_mhz_per_s", "mean"),
            mean_energy_throughput=("energy_throughput", "mean"),
        )
        .sort_values(["delay_min", "b_response_mhz_per_pu_min"])
    )


def state_machine_summary(events: pd.DataFrame) -> pd.DataFrame:
    t = trigger_offsets(events)
    matched = t[t["forecast_matched"]].copy()
    rows = [
        {
            "state_or_metric": "core_scenarios_total",
            "value": float(len(events)),
            "description": "问题一核心场景库进入问题三反事实评估的事件数",
        },
        {
            "state_or_metric": "direct_problem2_trigger_matches",
            "value": float(t["forecast_matched"].sum()),
            "description": "可在问题二 H=60 高风险触发窗口中直接匹配到的核心事件数",
        },
        {
            "state_or_metric": "direct_match_share",
            "value": float(t["forecast_matched"].mean()),
            "description": "直接触发匹配比例；未匹配事件多来自非测试窗口或采样接口之外",
        },
    ]
    if not matched.empty:
        rows.extend(
            [
                {
                    "state_or_metric": "median_forecast_lead_min",
                    "value": float(matched["forecast_lead_min"].median()),
                    "description": "直接匹配事件的中位提前量",
                },
                {
                    "state_or_metric": "p90_forecast_lead_min",
                    "value": float(matched["forecast_lead_min"].quantile(0.90)),
                    "description": "直接匹配事件的 90% 分位提前量",
                },
                {
                    "state_or_metric": "mean_calibrated_start_probability",
                    "value": float(matched["calibrated_start_probability"].mean()),
                    "description": "直接匹配触发窗口的平均校准事件起始概率",
                },
            ]
        )
    return pd.DataFrame(rows)


def write_outputs(
    events: pd.DataFrame,
    metrics: pd.DataFrame,
    representative: pd.DataFrame,
    trigger_metrics: pd.DataFrame,
    capacity: pd.DataFrame,
    delay: pd.DataFrame,
    scenario_count: int,
) -> None:
    metrics.to_csv(TABLES / "event_controller_metrics.csv", index=False, encoding="utf-8-sig")
    summarize_metrics(metrics).to_csv(TABLES / "controller_summary.csv", index=False, encoding="utf-8-sig")
    (
        metrics[metrics["controller"] != "No control"]
        .groupby(["event_type", "controller"], as_index=False)
        .agg(
            events=("event_id", "nunique"),
            mean_risk_integral=("risk_integral", "mean"),
            mean_energy_throughput=("energy_throughput", "mean"),
            mean_violation_minutes=("violation_minutes", "mean"),
        )
        .to_csv(TABLES / "event_type_controller_summary.csv", index=False, encoding="utf-8-sig")
    )
    representative.to_csv(TRAJECTORIES / "representative_event_counterfactual.csv", index=False, encoding="utf-8-sig")
    trigger_metrics.to_csv(TABLES / "trigger_contribution_event_metrics.csv", index=False, encoding="utf-8-sig")
    if not trigger_metrics.empty:
        summarize_metrics(
            pd.concat(
                [
                    trigger_metrics,
                    metrics[
                        (metrics["controller"] == "No control")
                        & (metrics["event_id"].isin(trigger_metrics["event_id"].unique()))
                    ],
                ],
                ignore_index=True,
            )
        ).to_csv(TABLES / "trigger_contribution_summary.csv", index=False, encoding="utf-8-sig")
    capacity.to_csv(TABLES / "capacity_sensitivity.csv", index=False, encoding="utf-8-sig")
    delay.to_csv(TABLES / "delay_sensitivity.csv", index=False, encoding="utf-8-sig")
    state_machine_summary(events).to_csv(TABLES / "state_machine_trigger_summary.csv", index=False, encoding="utf-8-sig")

    summary = {
        "horizon_min": HORIZON,
        "scenario_count_per_mpc": scenario_count,
        "evaluated_events": int(events["event_id"].nunique()),
        "controllers": sorted(metrics["controller"].unique().tolist()),
        "outputs": {
            "tables": str(TABLES.relative_to(ROOT)),
            "trajectories": str(TRAJECTORIES.relative_to(ROOT)),
            "figures": str(FIGURES.relative_to(ROOT)),
        },
        "model_boundary": [
            "Minute-scale counterfactual simulation, not second-scale closed-loop grid control.",
            "Storage/IBR response gain is a normalized sensitivity parameter, not identified uniquely from passive frequency data.",
            "Problem 2 direct trigger matches are reported separately because its prediction files are test-window outputs.",
        ],
    }
    (OUT / "problem3_run_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Problem 3 scenario-robust storage/IBR response optimization.")
    parser.add_argument("--max-events", type=int, default=None, help="Use top N core scenarios for smoke tests.")
    parser.add_argument("--scenario-count", type=int, default=10, help="Top matching scenarios per MPC solve.")
    parser.add_argument("--trigger-max-events", type=int, default=80)
    parser.add_argument("--sensitivity-events", type=int, default=24)
    args = parser.parse_args()

    warnings.filterwarnings("ignore", category=FutureWarning)
    ensure_dirs()
    events, _ = load_core_trajectories(args.max_events)
    if events.empty:
        raise RuntimeError("No usable core event trajectories were reconstructed.")
    metrics, representative = run_main_experiment(events, args.scenario_count)
    trigger_metrics = run_trigger_contribution(events, args.scenario_count, args.trigger_max_events)
    capacity = run_capacity_sensitivity(events, args.scenario_count, args.sensitivity_events)
    delay = run_delay_sensitivity(events, args.scenario_count, args.sensitivity_events)
    write_outputs(events, metrics, representative, trigger_metrics, capacity, delay, args.scenario_count)
    print(f"[problem3] Done. Outputs written to {OUT}")


if __name__ == "__main__":
    main()
