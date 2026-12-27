from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "problem5"
TABLES = RESULTS / "tables"


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def pct(x: float) -> float:
    return round(100.0 * float(x), 2)


def controller_cn(name: str) -> str:
    mapping = {
        "No control": "无控制",
        "Deadband droop": "死区下垂",
        "PI": "PI",
        "Leaky integral": "泄漏积分",
        "Forecast-triggered droop": "预测触发下垂",
        "Forecast-triggered Scenario MPC": "预测触发Scenario MPC",
        "Reactive Scenario MPC": "反应式Scenario MPC",
    }
    return mapping.get(str(name), str(name))


def build_interface_table(summary: dict) -> pd.DataFrame:
    rows = [
        {
            "problem": "问题一",
            "core_output": "RI_t、阈值、完整事件库、600个核心场景、边界效应画像",
            "quantitative_anchor": f"完整事件库{summary['problem1_events']:,}个；核心场景库600个",
            "problem5_use": "确定风险结构、事件类型、部署优先级和策略触发场景",
        },
        {
            "problem": "问题二",
            "core_output": "H=60事件起始概率、风险窗口概率、未来RI分位数、触发窗口",
            "quantitative_anchor": "H=60风险窗口PR-AUC=0.582；事件起始PR-AUC=0.654",
            "problem5_use": "作为Prepare/Strong状态切换、提前量补偿和SOC准备的输入",
        },
        {
            "problem": "问题三",
            "core_output": "593个可重构事件的快速响应反事实指标、触发贡献、能耗和SOC",
            "quantitative_anchor": "预测触发Scenario MPC平均RI削减6.81%，越界时间削减33.79%",
            "problem5_use": "形成实时控制候选、辅助服务风险削减结算和控制代价项",
        },
        {
            "problem": "问题四",
            "core_output": "容量敏感性、CVaR尾部风险、事件类型自适应、低惯量压力测试",
            "quantitative_anchor": "Pmax=0.5/Emax=15为日常下界；Pmax=1.0/Emax=30为尾部治理建议",
            "problem5_use": "形成最终容量区间、部署边界和风险-成本综合评价",
        },
        {
            "problem": "问题五",
            "core_output": "分层运行策略、风险削减型辅助服务机制、部署路线和闭环治理框架",
            "quantitative_anchor": "输出可执行策略矩阵与FFRRS结算指标",
            "problem5_use": "把前四问技术结果转化为真实电网运行决策方案",
        },
    ]
    return pd.DataFrame(rows)


def build_strategy_score(strategy: pd.DataFrame) -> pd.DataFrame:
    balanced = strategy[strategy["weight_scheme"] == "balanced"].copy()
    balanced = balanced[balanced["controller"] != "No control"].copy()
    max_bad = balanced["cvar95_bad_delta"].max()
    max_op = balanced["op_cost_norm"].max()

    balanced["tail_robust_score"] = 1.0 - balanced["cvar95_bad_delta"] / max_bad
    balanced["safety_raw"] = (
        0.30 * balanced["eta_ri"]
        + 0.30 * balanced["eta_t"]
        + 0.25 * balanced["eta_a"]
        + 0.15 * balanced["tail_robust_score"]
    )
    balanced["safety_score"] = balanced["safety_raw"] / balanced["safety_raw"].max()
    balanced["op_cost_scaled"] = balanced["op_cost_norm"] / max_op
    balanced["bad_tail_scaled"] = balanced["cvar95_bad_delta"] / max_bad
    balanced["cap_cost_scaled"] = balanced["cap_cost_norm"]

    balanced["U_balanced"] = 100.0 * (
        0.55 * balanced["safety_score"]
        - 0.20 * balanced["op_cost_scaled"]
        - 0.15 * balanced["bad_tail_scaled"]
        - 0.10 * balanced["cap_cost_scaled"]
    )
    balanced["U_safety_first"] = 100.0 * (
        0.70 * balanced["safety_score"]
        - 0.10 * balanced["op_cost_scaled"]
        - 0.15 * balanced["bad_tail_scaled"]
        - 0.05 * balanced["cap_cost_scaled"]
    )
    balanced["U_cost_first"] = 100.0 * (
        0.45 * balanced["safety_score"]
        - 0.30 * balanced["op_cost_scaled"]
        - 0.10 * balanced["bad_tail_scaled"]
        - 0.15 * balanced["cap_cost_scaled"]
    )

    role_map = {
        "Deadband droop": "低成本保底",
        "PI": "反应式基准",
        "Leaky integral": "SOC友好型反应式控制",
        "Forecast-triggered droop": "日常均衡推荐",
        "Forecast-triggered Scenario MPC": "边界/尾部风险治理",
    }
    balanced["controller_cn"] = balanced["controller"].map(controller_cn)
    balanced["role"] = balanced["controller"].map(role_map)

    columns = [
        "controller",
        "controller_cn",
        "eta_ri",
        "eta_t",
        "eta_a",
        "energy_throughput",
        "op_cost_norm",
        "cap_cost_norm",
        "cvar95_bad_delta",
        "safety_score",
        "U_cost_first",
        "U_balanced",
        "U_safety_first",
        "role",
    ]
    out = balanced[columns].copy()
    for col in ["eta_ri", "eta_t", "eta_a"]:
        out[col + "_pct"] = out[col].map(pct)
    for col in ["safety_score", "U_cost_first", "U_balanced", "U_safety_first"]:
        out[col] = out[col].round(2)
    for col in ["energy_throughput", "op_cost_norm", "cap_cost_norm", "cvar95_bad_delta"]:
        out[col] = out[col].round(3)
    return out


def build_strategy_matrix(adaptive: pd.DataFrame) -> pd.DataFrame:
    service_focus = {
        "交易/调度边界事件": "提前可用性、尾部越界削减、MPC可用性",
        "大偏差事件": "快速能量支撑、越界时间削减、单位能量收益",
        "高变化率事件": "响应速度、动作平滑性、过控制惩罚",
        "分钟极差事件": "保守响应、动作次数控制、SOC恢复",
        "高波动事件": "SOC维持、稳健性、重复触发抑制",
    }
    capacity = {
        "交易/调度边界事件": "Pmax≈1.0, Emax≈30 p.u.-min",
        "大偏差事件": "Pmax≈0.5, Emax≈15 p.u.-min",
        "高变化率事件": "Pmax≈0.5起，按低惯量压力重调",
        "分钟极差事件": "Pmax≈0.5起，优先限制爬坡",
        "高波动事件": "Pmax≈0.5, 保持SOC余量",
    }
    guard = {
        "交易/调度边界事件": "启用CVaR尾部约束和终端SOC恢复",
        "大偏差事件": "避免过度MPC动作，优先预测触发下垂",
        "高变化率事件": "收紧|u_t-u_{t-1}|和CVaR_bad权重",
        "分钟极差事件": "提高q_Deltau和Cooldown门槛",
        "高波动事件": "限制重复触发并设置SOC安全区间",
    }
    out = adaptive.copy()
    out["safety_controller_cn"] = out["safety_controller"].map(controller_cn)
    out["efficiency_controller_cn"] = out["efficiency_controller"].map(controller_cn)
    out["capacity_recommendation"] = out["event_type"].map(capacity)
    out["service_focus"] = out["event_type"].map(service_focus)
    out["safeguard"] = out["event_type"].map(guard)
    out["safety_eta_ri_pct"] = out["safety_eta_ri"].map(pct)
    out["safety_eta_t_pct"] = out["safety_eta_t"].map(pct)
    return out


def build_service_components() -> pd.DataFrame:
    rows = [
        ["容量可用性", "Pay_avail", "pi_P P_avail + pi_E E_avail", "高风险窗口前的功率/能量预留", "鼓励资源提前占用可用余量"],
        ["预测提前量", "Pay_lead", "pi_L min(LeadTime/Lmax,1) I(SOC安全)", "问题二触发窗口和LeadTime", "把预测贡献转化为可结算价值"],
        ["动作能量", "Pay_energy", "pi_u sum |u_t| Delta t", "实际快速有功动作能量", "补偿设备动作成本，但不能单独主导"],
        ["风险削减", "Pay_risk", "pi_R(lambda_1 Delta J_RI + lambda_2 Delta T_vio + lambda_3 Delta A_vio)", "反事实基准相对真实执行轨迹", "核心收益项，防止只按电量付费"],
        ["尾部治理", "Pay_tail", "pi_T [CVaR_ref - CVaR_act]_+", "最危险5%事件的残余风险", "引导资源服务尾部频率安全"],
        ["SOC恢复惩罚", "Pen_soc", "pi_SOC |E_end-E_ref|", "事件后SOC偏差", "保证可持续响应能力"],
        ["过控制惩罚", "Pen_bad", "pi_bad [J_RI_act-J_RI_ref]_+", "控制后风险恶化", "抑制高变化率/高波动场景中的局部恶化"],
    ]
    return pd.DataFrame(rows, columns=["component", "symbol", "formula", "measurement", "settlement_role"])


def build_deployment_maturity() -> pd.DataFrame:
    rows = [
        ["研究验证", "<0.40", "分钟级频率、公开历史数据、反事实仿真", "复现实证风险画像、预警性能和控制敏感性", "不接入真实设备，仅用于规划和机制论证"],
        ["离线试点", "0.40-0.70", "秒级频率、质量标识、设备静态约束、市场规则草案", "完成离线回放、参数校准和异常触发审计", "可形成试点运行规程但不闭环控制"],
        ["影子运行", "0.70-0.85", "实时数据流、控制建议日志、SOC/功率/延迟记录", "模型实时给建议并记录若执行的收益与风险", "积累输入输出轨迹，为闭环控制辨识做准备"],
        ["受限闭环", ">=0.85", "秒级闭环接口、保护逻辑、通信安全、结算审计", "小容量、小范围、可退出闭环试点", "逐步推广到预测触发快速频率风险削减服务"],
    ]
    return pd.DataFrame(rows, columns=["stage", "DRI_range", "required_data", "acceptance", "deployment_boundary"])


def build_final_recommendations() -> pd.DataFrame:
    rows = [
        [
            "日常低成本运行",
            "p_start<p_strong 且 q0.95^RI<theta0.995",
            "Pmax≈0.5, Emax≈15 p.u.-min",
            "死区下垂或预测触发下垂",
            "容量可用性、动作能量、越界时间削减",
            "满足20%越界时间削减目标，控制代价较低",
        ],
        [
            "边界事件/尾部风险",
            "p_start>=p_pre, q0.95^RI>=theta0.995 且边界事件概率高",
            "Pmax≈1.0, Emax≈30 p.u.-min",
            "预测触发Scenario MPC + CVaR约束",
            "提前量、尾部CVaR削减、SOC恢复",
            "边界事件RI削减14.53%，越界削减47.33%",
        ],
        [
            "高变化率/分钟极差/高波动",
            "对应事件类型概率占主导",
            "从Pmax≈0.5起，按事件类型重调",
            "预测触发下垂或保守CVaR-MPC",
            "平滑性、过控制惩罚、重复触发抑制",
            "MPC需加强爬坡、CVaR_bad和SOC恢复约束",
        ],
        [
            "低惯量压力",
            "gamma<=0.8 或新能源渗透率继续上升",
            "当前未调参网格不足，需扩容或重调参",
            "秒级数据驱动的重校准控制",
            "设备约束、响应延迟、保护逻辑、通信安全",
            "当前分钟级反事实结果只支持方向性决策",
        ],
    ]
    return pd.DataFrame(rows, columns=["scenario", "trigger_condition", "capacity", "control", "service_focus", "reason"])


def build_summary(
    strategy: pd.DataFrame,
    capacity: pd.DataFrame,
    trigger: pd.DataFrame,
    model_metrics: pd.DataFrame,
) -> dict:
    p3_mpc = strategy[
        (strategy["weight_scheme"] == "balanced")
        & (strategy["controller"] == "Forecast-triggered Scenario MPC")
    ].iloc[0]
    p3_trigger = trigger[trigger["controller"] == "Forecast-triggered Scenario MPC"].iloc[0]
    h60_risk = model_metrics[
        (model_metrics["model"] == "Calibrated GBDT")
        & (model_metrics["task"] == "风险窗口")
        & (model_metrics["horizon_min"] == 60)
    ].iloc[0]
    h60_start = model_metrics[
        (model_metrics["model"] == "Calibrated GBDT")
        & (model_metrics["task"] == "提前预警")
        & (model_metrics["horizon_min"] == 60)
    ].iloc[0]
    daily = capacity[capacity["pmax_scale"] == 0.5].iloc[0]
    tail = capacity[capacity["pmax_scale"] == 1.0].iloc[0]
    return {
        "problem1_events": 141028,
        "core_events": 600,
        "usable_problem3_events": 593,
        "h60_risk_window_pr_auc": float(h60_risk["pr_auc"]),
        "h60_event_start_pr_auc": float(h60_start["pr_auc"]),
        "problem3_trigger_subset_events": int(p3_trigger["events"]),
        "problem3_triggered_mpc_ri_reduction": float(p3_trigger["mean_risk_reduction_rate"]),
        "problem3_triggered_mpc_violation_time_reduction": float(p3_trigger["mean_violation_time_reduction_rate"]),
        "problem4_balanced_mpc_ri_reduction": float(p3_mpc["eta_ri"]),
        "problem4_balanced_mpc_violation_time_reduction": float(p3_mpc["eta_t"]),
        "problem4_balanced_mpc_violation_area_reduction": float(p3_mpc["eta_a"]),
        "daily_pmax": float(daily["pmax_scale"]),
        "daily_emax": float(daily["emax_equiv_min"]),
        "daily_violation_reduction": float(daily["mean_violation_time_reduction_rate"]),
        "tail_pmax": float(tail["pmax_scale"]),
        "tail_emax": float(tail["emax_equiv_min"]),
        "tail_violation_reduction": float(tail["mean_violation_time_reduction_rate"]),
    }


def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    p4_tables = ROOT / "results" / "problem4" / "tables"
    p3_tables = ROOT / "results" / "problem3" / "tables"
    p2_tables = ROOT / "results" / "problem2" / "tables"

    strategy = read_csv(p4_tables / "strategy_weighted_metrics.csv")
    adaptive = read_csv(p4_tables / "adaptive_strategy_recommendation.csv")
    capacity = read_csv(p4_tables / "capacity_sensitivity_enriched.csv")
    inertia = read_csv(p4_tables / "low_inertia_stress_test.csv")
    trigger = read_csv(p3_tables / "trigger_contribution_summary.csv")
    model_metrics = read_csv(p2_tables / "model_comparison_by_horizon.csv")

    summary = build_summary(strategy, capacity, trigger, model_metrics)

    outputs = {
        "q5_input_output_interface.csv": build_interface_table(summary),
        "q5_strategy_score.csv": build_strategy_score(strategy),
        "q5_event_strategy_matrix.csv": build_strategy_matrix(adaptive),
        "q5_service_components.csv": build_service_components(),
        "q5_deployment_maturity.csv": build_deployment_maturity(),
        "q5_final_recommendations.csv": build_final_recommendations(),
        "q5_low_inertia_boundary.csv": inertia,
    }
    for name, frame in outputs.items():
        frame.to_csv(TABLES / name, index=False, encoding="utf-8-sig")

    (RESULTS / "problem5_run_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"Wrote Problem 5 decision tables to {TABLES}")


if __name__ == "__main__":
    main()
