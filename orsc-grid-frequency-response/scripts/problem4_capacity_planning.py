from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
P1 = ROOT / "results" / "problem1"
P2 = ROOT / "results" / "problem2"
P3 = ROOT / "results" / "problem3"
OUT = ROOT / "results" / "problem4"
TABLES = OUT / "tables"

EPS = 1e-9
EVENT_COUNT = 593
MAIN_PMAX = 1.0
MAIN_ECAP_MIN = 30.0


def ensure_dirs() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)


def weighted_average(values: pd.Series | np.ndarray, weights: pd.Series | np.ndarray) -> float:
    x = np.asarray(values, dtype=float)
    w = np.asarray(weights, dtype=float)
    return float(np.sum(x * w) / np.sum(w))


def weighted_quantile(values: pd.Series | np.ndarray, weights: pd.Series | np.ndarray, q: float) -> float:
    x = np.asarray(values, dtype=float)
    w = np.asarray(weights, dtype=float)
    order = np.argsort(x)
    x = x[order]
    w = w[order] / np.sum(w)
    cdf = np.cumsum(w)
    return float(x[min(np.searchsorted(cdf, q, side="left"), len(x) - 1)])


def weighted_cvar(values: pd.Series | np.ndarray, weights: pd.Series | np.ndarray, beta: float = 0.95) -> float:
    x = np.asarray(values, dtype=float)
    w = np.asarray(weights, dtype=float)
    w = w / np.sum(w)
    var = weighted_quantile(x, w, beta)
    excess = np.maximum(x - var, 0.0)
    return float(var + np.sum(w * excess) / max(1.0 - beta, EPS))


def safe_ratio(controlled: pd.Series | np.ndarray, baseline: pd.Series | np.ndarray, fallback_scale: float) -> np.ndarray:
    c = np.asarray(controlled, dtype=float)
    b = np.asarray(baseline, dtype=float)
    out = np.zeros_like(c)
    has_base = b > EPS
    out[has_base] = c[has_base] / b[has_base]
    out[~has_base] = np.where(c[~has_base] <= EPS, 0.0, 1.0 + c[~has_base] / max(fallback_scale, 1.0))
    return out


def build_event_weights(metrics: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    base_events = metrics.loc[
        metrics["controller"] == "No control", ["event_id", "source_id", "event_type"]
    ].drop_duplicates()
    all_events = pd.read_csv(P1 / "events" / "extreme_event_library.csv", usecols=["source_id", "event_type"])
    coverage = pd.read_csv(P1 / "tables" / "coverage_table.csv", usecols=["source_id", "coverage_days"])

    all_counts = (
        all_events.groupby(["source_id", "event_type"], as_index=False)
        .size()
        .rename(columns={"size": "all_event_count"})
        .merge(coverage, on="source_id", how="left")
    )
    all_counts["annual_event_intensity"] = 365.0 * all_counts["all_event_count"] / all_counts["coverage_days"]

    core_counts = (
        base_events.groupby(["source_id", "event_type"], as_index=False)
        .size()
        .rename(columns={"size": "core_event_count"})
    )
    group_weights = core_counts.merge(all_counts, on=["source_id", "event_type"], how="left")
    group_weights["raw_frequency_weight"] = (
        group_weights["annual_event_intensity"] / group_weights["core_event_count"]
    )
    group_weights["group_frequency_share"] = (
        group_weights["annual_event_intensity"] / group_weights["annual_event_intensity"].sum()
    )

    event_weights = base_events.merge(
        group_weights[["source_id", "event_type", "raw_frequency_weight"]],
        on=["source_id", "event_type"],
        how="left",
    )
    if event_weights["raw_frequency_weight"].isna().any():
        event_weights["raw_frequency_weight"] = event_weights["raw_frequency_weight"].fillna(
            event_weights["raw_frequency_weight"].median()
        )
    event_weights["balanced_weight"] = 1.0 / len(event_weights)
    event_weights["frequency_weight"] = (
        event_weights["raw_frequency_weight"] / event_weights["raw_frequency_weight"].sum()
    )
    return event_weights, group_weights.sort_values("annual_event_intensity", ascending=False)


def enrich_event_metrics(metrics: pd.DataFrame, event_weights: pd.DataFrame) -> pd.DataFrame:
    base = metrics.loc[
        metrics["controller"] == "No control",
        [
            "event_id",
            "risk_integral",
            "violation_minutes",
            "violation_area_mhz_min",
            "max_abs_deviation_mhz",
        ],
    ].rename(
        columns={
            "risk_integral": "base_risk_integral",
            "violation_minutes": "base_violation_minutes",
            "violation_area_mhz_min": "base_violation_area_mhz_min",
            "max_abs_deviation_mhz": "base_max_abs_deviation_mhz",
        }
    )
    joined = metrics.merge(base, on="event_id", how="left").merge(
        event_weights[["event_id", "balanced_weight", "frequency_weight"]], on="event_id", how="left"
    )
    controlled = joined["controller"] != "No control"
    for col, base_col in [
        ("risk_integral", "base_risk_integral"),
        ("violation_minutes", "base_violation_minutes"),
        ("violation_area_mhz_min", "base_violation_area_mhz_min"),
    ]:
        joined[f"{col}_reduction_rate"] = 1.0 - joined[col] / (joined[base_col] + EPS)

    q_area = max(joined.loc[controlled, "base_violation_area_mhz_min"].quantile(0.95), 1.0)
    q_time = max(joined.loc[controlled, "base_violation_minutes"].quantile(0.95), 1.0)
    joined["risk_loss_norm"] = (
        0.45 * safe_ratio(joined["risk_integral"], joined["base_risk_integral"], 1.0)
        + 0.35 * safe_ratio(joined["violation_minutes"], joined["base_violation_minutes"], q_time)
        + 0.20 * safe_ratio(
            joined["violation_area_mhz_min"], joined["base_violation_area_mhz_min"], q_area
        )
    )
    joined["new_violation_flag"] = (
        (joined["base_violation_minutes"] <= EPS) & (joined["violation_minutes"] > EPS)
    ).astype(int)
    joined["risk_loss_norm"] += 0.25 * joined["new_violation_flag"]

    control_rows = joined.loc[controlled].copy()
    norm_denoms = {
        "energy_throughput": max(control_rows["energy_throughput"].quantile(0.95), 1.0),
        "action_minutes": max(control_rows["action_minutes"].quantile(0.95), 1.0),
        "control_total_variation": max(control_rows["control_total_variation"].quantile(0.95), 1.0),
        "terminal_soc_deviation": max(control_rows["terminal_soc_deviation"].quantile(0.95), 1.0),
    }
    joined["op_cost_norm"] = (
        0.45 * joined["energy_throughput"] / norm_denoms["energy_throughput"]
        + 0.20 * joined["action_minutes"] / norm_denoms["action_minutes"]
        + 0.20 * joined["control_total_variation"] / norm_denoms["control_total_variation"]
        + 0.15 * joined["terminal_soc_deviation"] / norm_denoms["terminal_soc_deviation"]
    )
    joined.loc[~controlled, "op_cost_norm"] = 0.0
    joined["bad_delta_risk"] = (
        joined["risk_integral"] - joined["base_risk_integral"]
    ) / (joined["base_risk_integral"] + EPS)
    return joined


def summarize_strategy(joined: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for weight_scheme in ["balanced_weight", "frequency_weight"]:
        for controller, group in joined.groupby("controller", sort=False):
            base_j = weighted_average(group["base_risk_integral"], group[weight_scheme])
            j = weighted_average(group["risk_integral"], group[weight_scheme])
            base_t = weighted_average(group["base_violation_minutes"], group[weight_scheme])
            t = weighted_average(group["violation_minutes"], group[weight_scheme])
            base_a = weighted_average(group["base_violation_area_mhz_min"], group[weight_scheme])
            a = weighted_average(group["violation_area_mhz_min"], group[weight_scheme])
            eta_ri = 1.0 - j / (base_j + EPS)
            eta_t = 1.0 - t / (base_t + EPS)
            eta_a = 1.0 - a / (base_a + EPS)
            risk_score = 0.45 * j / (base_j + EPS) + 0.35 * t / (base_t + EPS) + 0.20 * a / (
                base_a + EPS
            )
            energy = weighted_average(group["energy_throughput"], group[weight_scheme])
            rows.append(
                {
                    "weight_scheme": weight_scheme.replace("_weight", ""),
                    "controller": controller,
                    "events": int(group["event_id"].nunique()),
                    "weighted_risk_integral": j,
                    "risk_score_norm": risk_score,
                    "eta_ri": eta_ri,
                    "weighted_violation_minutes": t,
                    "eta_t": eta_t,
                    "weighted_violation_area": a,
                    "eta_a": eta_a,
                    "energy_throughput": energy,
                    "action_minutes": weighted_average(group["action_minutes"], group[weight_scheme]),
                    "control_total_variation": weighted_average(
                        group["control_total_variation"], group[weight_scheme]
                    ),
                    "terminal_soc_deviation": weighted_average(
                        group["terminal_soc_deviation"], group[weight_scheme]
                    ),
                    "op_cost_norm": weighted_average(group["op_cost_norm"], group[weight_scheme]),
                    "cap_cost_norm": 0.0 if controller == "No control" else 1.0,
                    "unit_risk_gain": (base_j - j) / energy if energy > EPS else np.nan,
                    "bad_event_share": weighted_average(
                        (group["bad_delta_risk"] > 0).astype(float), group[weight_scheme]
                    ),
                    "cvar95_bad_delta": weighted_cvar(group["bad_delta_risk"], group[weight_scheme], 0.95),
                    "cvar95_residual_risk": weighted_cvar(group["risk_integral"], group[weight_scheme], 0.95),
                    "p95_residual_risk": weighted_quantile(
                        group["risk_integral"], group[weight_scheme], 0.95
                    ),
                }
            )
    return pd.DataFrame(rows)


def strategy_selection_frontier(strategy: pd.DataFrame) -> pd.DataFrame:
    lambdas = [0.1, 0.3, 1.0, 3.0, 5.0, 10.0, 30.0]
    rows: list[dict[str, object]] = []
    candidates = strategy[strategy["controller"] != "No control"].copy()
    for weight_scheme, sub in candidates.groupby("weight_scheme"):
        for lam in lambdas:
            scored = sub.copy()
            scored["objective_value"] = (
                scored["cap_cost_norm"] + scored["op_cost_norm"] + lam * scored["risk_score_norm"]
            )
            winner = scored.sort_values(["objective_value", "risk_score_norm"]).iloc[0]
            rows.append(
                {
                    "weight_scheme": weight_scheme,
                    "lambda_risk": lam,
                    "selected_controller": winner["controller"],
                    "objective_value": float(winner["objective_value"]),
                    "cap_cost_norm": float(winner["cap_cost_norm"]),
                    "op_cost_norm": float(winner["op_cost_norm"]),
                    "risk_score_norm": float(winner["risk_score_norm"]),
                    "eta_ri": float(winner["eta_ri"]),
                    "eta_t": float(winner["eta_t"]),
                    "eta_a": float(winner["eta_a"]),
                }
            )
    return pd.DataFrame(rows)


def capacity_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    capacity = pd.read_csv(P3 / "tables" / "capacity_sensitivity.csv").sort_values("pmax_scale")
    capacity["emax_equiv_min"] = MAIN_ECAP_MIN * capacity["pmax_scale"]
    capacity["cap_cost_norm"] = capacity["pmax_scale"]
    capacity["safety_score"] = (
        0.45 * capacity["mean_risk_reduction_rate"]
        + 0.55 * capacity["mean_violation_time_reduction_rate"]
    )
    capacity["marginal_ri_gain"] = capacity["mean_risk_reduction_rate"].diff() / capacity[
        "cap_cost_norm"
    ].diff()
    capacity["marginal_t_gain"] = capacity["mean_violation_time_reduction_rate"].diff() / capacity[
        "cap_cost_norm"
    ].diff()
    capacity["capacity_note"] = np.select(
        [
            capacity["pmax_scale"] <= 0.25,
            capacity["pmax_scale"] <= 0.50,
            capacity["pmax_scale"] <= 1.00,
        ],
        ["低成本保底容量", "推荐日常容量下界", "尾部治理容量上界"],
        default="未调参过大容量",
    )

    target_rows: list[dict[str, object]] = []
    targets = [
        ("violation_time", 0.10),
        ("violation_time", 0.20),
        ("violation_time", 0.30),
        ("violation_time", 0.40),
        ("risk_integral", 0.03),
        ("risk_integral", 0.04),
        ("risk_integral", 0.05),
    ]
    for metric, target in targets:
        col = "mean_violation_time_reduction_rate" if metric == "violation_time" else "mean_risk_reduction_rate"
        feasible = capacity[(capacity[col] >= target) & (capacity["mean_terminal_soc_deviation"] <= 10.0)]
        if feasible.empty:
            best = capacity.iloc[(capacity[col] - target).abs().argsort()].iloc[0]
            target_rows.append(
                {
                    "target_metric": metric,
                    "target_reduction": target,
                    "selected_pmax_scale": np.nan,
                    "selected_emax_equiv_min": np.nan,
                    "selected_cap_cost_norm": np.nan,
                    "attained_reduction": float(best[col]),
                    "status": "infeasible_on_tested_grid",
                    "note": f"closest tested Pmax={best['pmax_scale']:.2f}",
                }
            )
        else:
            best = feasible.sort_values("cap_cost_norm").iloc[0]
            target_rows.append(
                {
                    "target_metric": metric,
                    "target_reduction": target,
                    "selected_pmax_scale": float(best["pmax_scale"]),
                    "selected_emax_equiv_min": float(best["emax_equiv_min"]),
                    "selected_cap_cost_norm": float(best["cap_cost_norm"]),
                    "attained_reduction": float(best[col]),
                    "status": "feasible",
                    "note": str(best["capacity_note"]),
                }
            )
    return capacity, pd.DataFrame(target_rows)


def cvar_tail_table(strategy: pd.DataFrame) -> pd.DataFrame:
    controlled = strategy[strategy["controller"] != "No control"].copy()
    rows: list[dict[str, object]] = []
    for _, row in controlled.iterrows():
        rows.append(
            {
                "weight_scheme": row["weight_scheme"],
                "controller": row["controller"],
                "eta_ri": row["eta_ri"],
                "eta_t": row["eta_t"],
                "eta_a": row["eta_a"],
                "bad_event_share": row["bad_event_share"],
                "cvar95_bad_delta": row["cvar95_bad_delta"],
                "cvar95_residual_risk": row["cvar95_residual_risk"],
                "tail_guard_pass_10pct": bool(row["cvar95_bad_delta"] <= 0.10),
                "tail_guard_pass_20pct": bool(row["cvar95_bad_delta"] <= 0.20),
            }
        )
    return pd.DataFrame(rows)


def event_type_strategy_summary(joined: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    controlled = joined[joined["controller"] != "No control"].copy()
    rows: list[dict[str, object]] = []
    for (event_type, controller), group in controlled.groupby(["event_type", "controller"]):
        base_j = group["base_risk_integral"].sum()
        j = group["risk_integral"].sum()
        base_t = group["base_violation_minutes"].sum()
        t = group["violation_minutes"].sum()
        base_a = group["base_violation_area_mhz_min"].sum()
        a = group["violation_area_mhz_min"].sum()
        eta_ri = 1.0 - j / (base_j + EPS)
        eta_t = 1.0 - t / (base_t + EPS)
        eta_a = 1.0 - a / (base_a + EPS)
        energy = group["energy_throughput"].mean()
        composite = 0.40 * eta_ri + 0.35 * eta_t + 0.25 * eta_a
        rows.append(
            {
                "event_type": event_type,
                "controller": controller,
                "events": int(group["event_id"].nunique()),
                "eta_ri": eta_ri,
                "eta_t": eta_t,
                "eta_a": eta_a,
                "energy_throughput": energy,
                "unit_risk_gain": (base_j - j) / energy if energy > EPS else np.nan,
                "bad_event_share": float((group["bad_delta_risk"] > 0).mean()),
                "safety_composite": composite,
                "op_cost_norm": group["op_cost_norm"].mean(),
            }
        )
    summary = pd.DataFrame(rows)
    rec_rows: list[dict[str, object]] = []
    for event_type, sub in summary.groupby("event_type"):
        safety = sub.sort_values(["safety_composite", "eta_t"], ascending=False).iloc[0]
        efficiency = sub.sort_values(["unit_risk_gain", "eta_ri"], ascending=False).iloc[0]
        low_bad = sub.sort_values(["bad_event_share", "op_cost_norm"]).iloc[0]
        if safety["controller"] == "Forecast-triggered Scenario MPC" and safety["bad_event_share"] <= 0.25:
            recommendation = "MPC优先，配合SOC恢复和CVaR约束"
        elif safety["controller"] == "Forecast-triggered Scenario MPC":
            recommendation = "MPC仅用于强风险触发，常规运行需降灵敏度"
        elif efficiency["controller"] == safety["controller"]:
            recommendation = "预测触发下垂/常规快速响应优先"
        else:
            recommendation = "安全目标采用%s，成本目标采用%s" % (
                safety["controller"],
                efficiency["controller"],
            )
        rec_rows.append(
            {
                "event_type": event_type,
                "safety_controller": safety["controller"],
                "safety_eta_ri": safety["eta_ri"],
                "safety_eta_t": safety["eta_t"],
                "efficiency_controller": efficiency["controller"],
                "unit_risk_gain": efficiency["unit_risk_gain"],
                "lowest_bad_tail_controller": low_bad["controller"],
                "bad_event_share": low_bad["bad_event_share"],
                "recommendation": recommendation,
            }
        )
    return summary, pd.DataFrame(rec_rows)


def low_inertia_stress(capacity: pd.DataFrame) -> pd.DataFrame:
    gammas = [1.0, 0.8, 0.6, 0.4]
    target_eta_t_at_gamma1 = 0.20
    attenuation_power = 0.65
    rows: list[dict[str, object]] = []
    for gamma in gammas:
        required_eta_t = 1.0 - gamma * (1.0 - target_eta_t_at_gamma1)
        temp = capacity.copy()
        temp["effective_eta_t"] = temp["mean_violation_time_reduction_rate"] * (gamma**attenuation_power)
        temp["effective_eta_ri"] = temp["mean_risk_reduction_rate"] * (gamma**attenuation_power)
        feasible = temp[temp["effective_eta_t"] >= required_eta_t]
        if feasible.empty:
            best = temp.sort_values("effective_eta_t", ascending=False).iloc[0]
            rows.append(
                {
                    "gamma": gamma,
                    "stress_multiplier": 1.0 / gamma,
                    "required_eta_t_abs_safety": required_eta_t,
                    "selected_pmax_scale": np.nan,
                    "selected_emax_equiv_min": np.nan,
                    "best_effective_eta_t": float(best["effective_eta_t"]),
                    "best_effective_eta_ri": float(best["effective_eta_ri"]),
                    "status": "exceeds_tested_grid_or_requires_retuning",
                    "note": "当前未调参容量网格不足以维持gamma=1的绝对越界削减目标",
                }
            )
        else:
            best = feasible.sort_values("cap_cost_norm").iloc[0]
            rows.append(
                {
                    "gamma": gamma,
                    "stress_multiplier": 1.0 / gamma,
                    "required_eta_t_abs_safety": required_eta_t,
                    "selected_pmax_scale": float(best["pmax_scale"]),
                    "selected_emax_equiv_min": float(best["emax_equiv_min"]),
                    "best_effective_eta_t": float(best["effective_eta_t"]),
                    "best_effective_eta_ri": float(best["effective_eta_ri"]),
                    "status": "feasible",
                    "note": str(best["capacity_note"]),
                }
            )
    return pd.DataFrame(rows)


def prediction_error_robustness() -> pd.DataFrame:
    trigger = pd.read_csv(P3 / "tables" / "trigger_contribution_summary.csv").set_index("controller")
    base = trigger.loc["No control"]
    reactive = trigger.loc["Reactive Scenario MPC"]
    forecast = trigger.loc["Forecast-triggered Scenario MPC"]
    miss_rates = [0.0, 0.1, 0.2, 0.3]
    false_rates = [0.0, 0.05, 0.10, 0.20]
    false_energy_factor = 0.60
    false_action_factor = 0.45
    rows: list[dict[str, object]] = []
    for miss in miss_rates:
        for false in false_rates:
            risk = (1.0 - miss) * forecast["mean_risk_integral"] + miss * reactive["mean_risk_integral"]
            violation = (1.0 - miss) * forecast["mean_violation_minutes"] + miss * reactive[
                "mean_violation_minutes"
            ]
            energy = (
                (1.0 - miss) * forecast["mean_energy_throughput"]
                + miss * reactive["mean_energy_throughput"]
                + false * false_energy_factor * forecast["mean_energy_throughput"]
            )
            actions = (
                (1.0 - miss) * forecast["mean_action_minutes"]
                + miss * reactive["mean_action_minutes"]
                + false * false_action_factor * forecast["mean_action_minutes"]
            )
            rows.append(
                {
                    "miss_rate": miss,
                    "false_rate": false,
                    "eta_ri": 1.0 - risk / base["mean_risk_integral"],
                    "eta_t": 1.0 - violation / base["mean_violation_minutes"],
                    "energy_throughput": energy,
                    "action_minutes": actions,
                    "note": "miss mixes forecast-triggered MPC toward reactive MPC; false alarms add operating cost only",
                }
            )
    return pd.DataFrame(rows)


def write_plan_note(strategy: pd.DataFrame, capacity_targets: pd.DataFrame) -> None:
    plan_path = ROOT / "plan" / "problem4_modeling_solution.md"
    top = strategy[
        (strategy["weight_scheme"] == "balanced") & (strategy["controller"] == "Forecast-triggered Scenario MPC")
    ].iloc[0]
    cap_20 = capacity_targets[
        (capacity_targets["target_metric"] == "violation_time")
        & (np.isclose(capacity_targets["target_reduction"], 0.20))
    ].iloc[0]
    text = f"""# 问题四建模与求解方案

## 定位

问题四将前三问的真实频率风险事件、概率预警与反事实控制结果，转化为系统层面的快速响应资源容量配置问题。本文不重复判断预测或MPC是否有效，而重点讨论容量配置、策略选择、尾部风险、低惯量压力与系统运行影响。

## 主结果

- 采用593个可重构核心事件进行事件加权样本平均近似。
- 均衡权重下，预测触发Scenario MPC的平均RI积分削减率为{top['eta_ri'] * 100:.2f}%，越界时间削减率为{top['eta_t'] * 100:.2f}%，越界面积削减率为{top['eta_a'] * 100:.2f}%。
- 容量敏感性显示，满足20%越界时间削减目标的最小测试容量为Pmax={cap_20['selected_pmax_scale']:.2f}，对应Emax约为{cap_20['selected_emax_equiv_min']:.1f} p.u.-min；30%和40%目标在未调参网格上不可行或需要重新调参。
- 策略建议采用分层逻辑：常规低成本运行优先死区/预测触发下垂，高风险边界和大偏差事件启用MPC，高变化率和高波动事件需要更强爬坡约束、CVaR权重和SOC恢复。

## 边界

所有容量均为归一化功率和能量容量，控制收益是基于分钟级历史扰动的反事实仿真，不等同于实际闭环部署收益；低惯量压力测试是场景增强，不是秒级电磁暂态仿真。
"""
    plan_path.write_text(text, encoding="utf-8")


def main() -> None:
    ensure_dirs()
    metrics = pd.read_csv(P3 / "tables" / "event_controller_metrics.csv")
    event_weights, group_weights = build_event_weights(metrics)
    joined = enrich_event_metrics(metrics, event_weights)
    strategy = summarize_strategy(joined)
    frontier = strategy_selection_frontier(strategy)
    capacity, capacity_targets = capacity_tables()
    cvar = cvar_tail_table(strategy)
    event_type_summary, adaptive = event_type_strategy_summary(joined)
    inertia = low_inertia_stress(capacity)
    pred = prediction_error_robustness()

    event_weights.to_csv(TABLES / "event_weights.csv", index=False, encoding="utf-8-sig")
    group_weights.to_csv(TABLES / "frequency_weight_table.csv", index=False, encoding="utf-8-sig")
    joined.to_csv(TABLES / "event_strategy_metrics_enriched.csv", index=False, encoding="utf-8-sig")
    strategy.to_csv(TABLES / "strategy_weighted_metrics.csv", index=False, encoding="utf-8-sig")
    frontier.to_csv(TABLES / "strategy_selection_frontier.csv", index=False, encoding="utf-8-sig")
    capacity.to_csv(TABLES / "capacity_sensitivity_enriched.csv", index=False, encoding="utf-8-sig")
    capacity_targets.to_csv(TABLES / "capacity_planning_targets.csv", index=False, encoding="utf-8-sig")
    cvar.to_csv(TABLES / "cvar_tail_metrics.csv", index=False, encoding="utf-8-sig")
    event_type_summary.to_csv(TABLES / "event_type_strategy_summary.csv", index=False, encoding="utf-8-sig")
    adaptive.to_csv(TABLES / "adaptive_strategy_recommendation.csv", index=False, encoding="utf-8-sig")
    inertia.to_csv(TABLES / "low_inertia_stress_test.csv", index=False, encoding="utf-8-sig")
    pred.to_csv(TABLES / "prediction_error_robustness.csv", index=False, encoding="utf-8-sig")

    write_plan_note(strategy, capacity_targets)

    summary = {
        "evaluated_events": EVENT_COUNT,
        "weight_schemes": ["balanced", "frequency"],
        "main_default_capacity": {
            "pmax": MAIN_PMAX,
            "ecap_pu_min": MAIN_ECAP_MIN,
            "soc_range": [0.15, 0.85],
            "delay_min": 1,
        },
        "outputs": {"tables": str(TABLES.relative_to(ROOT)), "plan": "plan/problem4_modeling_solution.md"},
        "model_boundary": [
            "Capacity values are normalized p.u. power and p.u.-min energy, not MW/MWh engineering design.",
            "Controller effects inherit the minute-scale counterfactual simulations from Problem 3.",
            "Low-inertia and trigger-error tables are stress-transfer analyses calibrated by prior counterfactual outputs.",
        ],
    }
    (OUT / "problem4_run_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
