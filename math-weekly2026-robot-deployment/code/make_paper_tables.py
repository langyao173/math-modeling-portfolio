# -*- coding: utf-8 -*-
"""由 results/ 下的结果文件生成论文中的数据表（LaTeX 三线表主体），并把图件按论文编号复制到 paper/figures/。"""
import json
import os
import shutil

import pandas as pd

from common import FIG, RES, ROOT

PAPER = os.path.join(ROOT, "paper")
TAB = os.path.join(PAPER, "tables")
os.makedirs(TAB, exist_ok=True)
os.makedirs(os.path.join(PAPER, "figures"), exist_ok=True)
rd = lambda f: pd.read_csv(os.path.join(RES, f), encoding="utf-8-sig")


def write(name, lines):
    with open(os.path.join(TAB, name), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def pct(v, n=1):
    return f"{100 * v:.{n}f}\\%"


def sgn(v, n=1, unit=""):
    """带正负号的数，负号用数学减号。"""
    s = f"{abs(v):.{n}f}{unit}"
    return ("$-$" if v < 0 else "$+$") + s if abs(v) >= 0.5 * 10 ** (-n) else f"{0:.{n}f}{unit}"


# ---------- 表：五种环境选择机制的对比与消融实验 ----------
a = rd("q3_algo_compare.csv").set_index("算法")
NAME = {"本文算法": "本文算法（NSGA-III 选择）", "NSGA-II": "NSGA-II（拥挤距离）", "SPEA2": "SPEA2（强度与密度）",
        "RVEA": "RVEA（参考向量）", "MOEA/D": "MOEA/D（分解）", "不设外部档案": "不设外部档案",
        "随机重置变异": "步长变异改为随机重置", "去掉下限修复": "去掉覆盖下限修复",
        "不剪枝": "不剪枝（2488 个配置，算子不变）", "朴素编码": "朴素编码（不剪枝，通用算子）"}
star = lambda nm, c: "" if nm == "本文算法" or not a.at[nm, "p_" + c] < 0.05 else "$^{*}$"
L = [r"\begin{tabular}{L{1.4cm}L{4.2cm}C{2.4cm}C{1.5cm}C{2.4cm}C{1.5cm}C{1.0cm}}", r"\toprule",
     r"类别 & 算法设置 & 四目标超体积 & 三目标\newline 超体积比 & IGD$^{+}$/$10^{-3}$ & 命中精确\newline 前沿点数 & 耗时/s \\", r"\midrule"]
GROUP = [("选择机制", ["本文算法", "NSGA-II", "SPEA2", "RVEA", "MOEA/D"]),
         ("消融实验", ["不设外部档案", "随机重置变异", "去掉下限修复", "不剪枝", "朴素编码"])]
for gi, (g, names) in enumerate(GROUP):
    if gi:
        L.append(r"\midrule")
    for k, nm in enumerate(names):
        r = a.loc[nm]
        row = [f"\\multirow{{{len(names)}}}{{*}}{{{g}}}" if k == 0 else "", NAME[nm],
               f"{r['HV4_均值']:.4f} $\\pm$ {r['HV4_标准差']:.4f}{star(nm, 'HV4')}",
               f"{pct(r['HV3比_均值'], 2)}{star(nm, 'HV3比')}",
               f"{1e3 * r['IGD+_均值']:.2f} $\\pm$ {1e3 * r['IGD+_标准差']:.2f}{star(nm, 'IGD+')}",
               f"{r['命中_均值']:.1f}{star(nm, '命中')}", "—" if nm == "不设外部档案" else f"{r['耗时_均值']:.1f}"]
        if nm == "本文算法":
            row = [row[0]] + [f"\\rec{{{c}}}" for c in row[1:]]
        L.append(" & ".join(row) + r" \\")
L += [r"\bottomrule", r"\end{tabular}"]
write("tab_algo.tex", L)

# ---------- 表：代表性折中方案与四种偏好情景下的折中解 ----------
p = rd("q3_representative.csv")
front = rd("q3_pareto_front.csv").set_index("编号")
pref = rd("q3_preference.csv")
HEAD = (r"方案 & 台数 & 全周期成本\newline /万元 & 有效替代\newline 人力/人 & 基尼\newline 系数 & 危险度加权\newline 覆盖率 & 任务\newline 覆盖率 & "
        r"年节约人工\newline 成本/万元 & 净现值\newline /万元 \\")
L = [r"\begin{tabular}{L{2.5cm}C{0.8cm}C{1.8cm}C{1.5cm}C{1.1cm}C{1.8cm}C{1.2cm}C{1.8cm}C{1.4cm}}", r"\toprule", HEAD, r"\midrule"]
name = {"A": "A 成本最省", "K": "K 拐点折中", "N": "N 净现值最大", "B": "B 效益最大"}
for _, r in p.iterrows():
    tag = r["方案"][0]
    row = [name[tag], f"{int(r['台数'])}", f"{r['全周期成本']:.1f}", f"{r['有效替代人力']:.1f}", f"{r['基尼系数']:.3f}",
           pct(r["危险度加权覆盖"]), pct(r["任务覆盖率"]), f"{r['年节约人工成本']:.1f}", f"{r['净现值']:.1f}"]
    if tag == "N":
        row = [f"\\rec{{{c}}}" for c in row]
    L.append(" & ".join(row) + r" \\")
L.append(r"\midrule")
for _, r in pref.iterrows():
    f = front.loc[int(r["前沿编号"])]
    L.append(" & ".join([r["偏好情景"], f"{int(r['台数'])}", f"{r['全周期成本']:.1f}", f"{r['有效替代人力']:.1f}", f"{r['基尼系数']:.3f}",
                         pct(r["危险度加权覆盖"]), pct(r["任务覆盖率"]), f"{f['年节约人工成本']:.1f}", f"{r['净现值']:.1f}"]) + r" \\")
L += [r"\bottomrule", r"\end{tabular}"]
write("tab_plans.tex", L)

# ---------- 表：推荐方案的分场景结果 ----------
s = rd("q3_scene_summary.csv")
L = [r"\begin{tabular}{L{2.1cm}C{1.4cm}C{1.35cm}C{1.35cm}C{1.05cm}C{1.4cm}C{1.7cm}C{1.7cm}C{1.1cm}C{1.05cm}}", r"\toprule",
     r"场景 & 部署站点\newline /站点数 & 轮式双臂\newline /台 & 履带特种\newline /台 & 任务\newline 覆盖率 & 有效替代\newline 人力/人 & 全周期成本\newline /万元 & 年节约人工\newline 成本/万元 & 净现值\newline /万元 & 效益\newline 成本比 \\", r"\midrule"]
for _, r in s.iterrows():
    if r["场景"] == "合计":
        L.append(r"\midrule")
    L.append(f"{r['场景']} & {int(r['部署站点'])}/{int(r['站点数'])} & {int(r['轮式双臂'])} & {int(r['履带特种'])} & {pct(r['覆盖率'])} & {r['有效替代人力']:.1f} & "
             f"{r['全周期成本']:.1f} & {r['年节约人工成本']:.1f} & {r['净现值']:.1f}".replace("-", "$-$") + f" & {r['效益成本比']:.2f} \\\\")
L += [r"\bottomrule", r"\end{tabular}"]
write("tab_scene_plan.tex", L)

# ---------- 表：四类扰动下沿用方案 N 与重新优化的结果 ----------
q = rd("q4_sensitivity.csv")
PICK = [("单价", "-15%", "单价", "$-15\\%$"), ("单价", "+15%", "", "$+15\\%$"),
        ("技术降价(补贴保持 30%)", "2029 系数 0.80", "技术降价", "系数 0.80"),
        ("补贴比例(单价不变)", "15%", "补贴退坡", "比例 15\\%"), ("补贴比例(单价不变)", "0%", "", "取消补贴"),
        ("采购年份(降价与退坡叠加)", "2028", "降价与退坡叠加", "2028 年购置"), ("采购年份(降价与退坡叠加)", "2029", "", "2029 年购置"),
        ("任务量", "-20%", "任务量", "$-20\\%$"), ("任务量", "+20%", "", "$+20\\%$")]
L = [r"\begin{tabular}{L{2.5cm}L{2.0cm}C{1.5cm}C{1.4cm}C{1.4cm}C{1.3cm}C{1.0cm}C{1.2cm}C{1.4cm}}", r"\toprule",
     r" & & \multicolumn{4}{c}{沿用方案 N} & \multicolumn{3}{c}{重新优化} \\ \cmidrule(lr){3-6}\cmidrule(lr){7-9}",
     r"扰动因素 & 水平 & 全周期成本变化 & 净现值/万元 & 净现值变化 & 任务覆盖率 & 台数 & 调整站点数 & 后悔值/万元 \\", r"\midrule"]
for fac, lev, lab, levlab in PICK:
    r = q[(q["因素"] == fac) & (q["水平"] == lev)].iloc[0]
    if lab and lab != "单价":
        L.append(r"\addlinespace[1pt]")
    L.append(" & ".join([lab, levlab, sgn(100 * r["成本变化率"], 1, "\\%"), f"{r['原方案_净现值']:.1f}", sgn(100 * r["净现值变化率"], 1, "\\%"),
                         pct(r["原方案_覆盖率"]), f"{int(r['重优化_台数'])}", f"{int(r['配置变化站点数'])}", f"{r['后悔值']:.1f}"]) + r" \\")
L += [r"\bottomrule", r"\end{tabular}"]
write("tab_perturb.tex", L)

# ---------- 表：六种采购策略在九个需求情景下的表现 ----------
t = rd("q4_sp_strategy.csv")
FIRST = {"随机规划": "33", "确定性滚动": "33", "一次到位": "37", "预留裕度": "39", "等待降价": "0", "按危险等级分三批": "12"}
L = [r"\begin{tabular}{L{3.0cm}C{1.7cm}C{1.6cm}C{1.7cm}C{2.6cm}C{1.7cm}C{1.8cm}}", r"\toprule",
     r"策略 & 2027 年\newline 购置台数 & 期望\newline 净现值 & 最坏情景\newline 净现值 & 最差 25\% 情景\newline 的净现值均值 & 期望三年\newline 支出 & 期望 2029\newline 年末台数 \\", r"\midrule"]
for _, r in t.iterrows():
    row = [r["策略"], FIRST[r["策略"]], f"{r['期望净现值']:.1f}", f"{r['最坏情景净现值']:.1f}", f"{r['最差25%情景均值']:.1f}",
           f"{r['期望三年支出']:.1f}", f"{r['期望2029台数']:.1f}"]
    if r["策略"] == "随机规划":
        row = [f"\\rec{{{v}}}" for v in row]
    L.append(" & ".join(row) + r" \\")
L += [r"\bottomrule", r"\end{tabular}"]
write("tab_strategy.tex", L)

# ---------- 表：滚动方案的年度资金安排（任务量持平的情景） ----------
b = rd("q4_budget_by_year.csv")
L = [r"\begin{tabular}{C{0.9cm}C{1.5cm}C{1.3cm}C{1.5cm}C{1.1cm}C{1.5cm}C{1.5cm}C{1.6cm}C{1.5cm}C{1.3cm}}", r"\toprule",
     r"年份 & 可用额度 & 净购置 & 站点配套 & 运维 & 支出合计 & 采购上限 & 采购占\newline 上限比例 & 累计台数 & 任务\newline 覆盖率 \\", r"\midrule"]
for _, r in b.iterrows():
    L.append(f"{int(r['年份'])} & {r['可用额度']:.1f} & {r['净购置']:.1f} & {r['配套']:.1f} & {r['运维']:.1f} & {r['支出合计']:.1f} & {r['采购上限']:.1f} & "
             f"{pct(r['净购置'] / r['采购上限'])} & {int(r['累计台数'])} & {pct(r['任务覆盖率'])} \\\\")
L += [r"\midrule", f"合计 & — & {b['净购置'].sum():.1f} & {b['配套'].sum():.1f} & {b['运维'].sum():.1f} & {b['支出合计'].sum():.1f} & — & — & — & — \\\\",
      r"\bottomrule", r"\end{tabular}"]
write("tab_budget.tex", L)

# ---------- 表：按机型与按聚类类别的主要参数均值 ----------
from model_base import P as PROD                                   # 附件 1 产品库（字段已规范命名）

cl = rd("q1_cluster.csv").set_index("产品")["聚类"]
PD = PROD.assign(聚类=cl, 万元产能=PROD["产能"] / PROD["单价"])
COLS = [("自由度", 1), ("负载", 1), ("续航", 1), ("精度", 2), ("泛化", 1), ("TRL", 1)]
L = [r"\begin{tabular}{L{1.7cm}C{0.75cm}C{1.05cm}C{0.85cm}C{0.85cm}C{1.4cm}C{0.85cm}C{0.7cm}C{3.45cm}C{1.4cm}C{1.45cm}}", r"\toprule",
     r"分组 & 款数 & 自由度 & 负载\newline /kg & 续航\newline /h & 定位精度\newline /mm & 智能\newline 泛化 & TRL & 单价均值（范围）\newline /万元 & 日均产能\newline /单 & 万元产能\newline（单/日） \\", r"\midrule"]
for key, names in [("机型", ["双足人形", "轮式双臂", "四足", "轮式单臂", "履带特种"]), ("聚类", ["旗舰型", "性价比主力", "特种专用"])]:
    if key == "聚类":
        L.append(r"\midrule")
    for nm in names:
        g = PD[PD[key] == nm]
        L.append(" & ".join([nm, str(len(g))] + [f"{g[c].mean():.{n}f}" for c, n in COLS] +
                            [f"{g['单价'].mean():.1f}（{g['单价'].min():.1f}—{g['单价'].max():.1f}）", f"{g['产能'].mean():.1f}",
                             f"{g['万元产能'].mean():.2f}"]) + r" \\")
L += [r"\bottomrule", r"\end{tabular}"]
write("tab_desc.tex", L)

# ---------- 附表：推荐方案 N 的逐站采购与部署清单 ----------
al = rd("q3_recommended_alloc.csv")
L = [r"\begin{tabular}{C{1.0cm}L{2.2cm}C{0.9cm}C{1.5cm}L{2.3cm}C{1.1cm}C{1.3cm}C{1.5cm}C{1.9cm}}", r"\toprule",
     r"站点 & 场景 & 危险等级 & 日均任务量/单 & 配置 & 适配分 & 覆盖率 & 全周期成本/万元 & 年节约人工成本/万元 \\", r"\midrule"]
for _, r in al.iterrows():
    none = int(r["台数"]) == 0
    L.append(" & ".join([r["站点"], r["场景"], r["危险等级"], f"{r['任务量']:.0f}", "无准入机型" if none else r["配置"].replace("×", " $\\times$ "),
                         "—" if none else str(r["适配分"]).replace(".0", ""), pct(r["覆盖率"]), "—" if none else f"{r['全周期成本']:.1f}",
                         "—" if none else f"{r['年节约人工成本']:.1f}"]) + r" \\")
tot = p[p["方案"].str.startswith("N")].iloc[0]
L += [r"\midrule", f"合计 & & & {al['任务量'].sum():.0f} & {int(al['台数'].sum())} 台 & & {pct(tot['任务覆盖率'])} & {tot['全周期成本']:.1f} & {tot['年节约人工成本']:.1f} \\\\",
      r"\bottomrule", r"\end{tabular}"]
write("tab_alloc.tex", L)

# ---------- 附表：设备共享的转运半径测算与调拨成本盈亏平衡 ----------
sh, sc_ = rd("q3_sharing.csv"), rd("q3_sharing_cost.csv")
L = [r"\begin{tabular}{C{1.15cm}C{1.45cm}C{1.45cm}C{1.45cm}C{1.1cm}C{1.5cm}C{1.35cm}C{1.35cm}C{1.4cm}C{1.5cm}}", r"\toprule",
     r"核算\newline 口径 & 共享半径\newline /km & 往返时间\newline /min & 候选线路\newline /条 & 采购\newline 台数 & 驻有设备\newline 的站点 & 任务\newline 覆盖率 & 设备\newline 利用率 & 净现值\newline /万元 & 较方案 N\newline 的增益 \\",
     r"\midrule"]
for k, r in sh.iterrows():
    base = r["口径"] == "不共享"
    if k and r["口径"] != sh.at[k - 1, "口径"] and not sh.at[k - 1, "口径"] == "不共享":
        L.append(r"\midrule")
    row = ["方案 N" if base else r["口径"], "—" if base else f"{r['半径']:.1f}", "—" if base else f"{r['往返时间_min']:.0f}",
           "—" if base else str(int(r["候选线路数"])), str(int(r["台数"])), str(int(r["驻有设备的站点"])), pct(r["任务覆盖率"]),
           "—" if r["口径"] == "乐观" else pct(r["产能利用率"]), f"{r['净现值']:.1f}",
           "—" if base else sgn(100 * r["增益占比"], 1, r"\%")]
    L.append(" & ".join(row) + r" \\")
    if base:
        L.append(r"\midrule")
L += [r"\bottomrule", r"\end{tabular}"]
write("tab_sharing.tex", L)
ref_r = json.load(open(os.path.join(RES, "q3_sharing.json"), encoding="utf-8"))["基准情形"]["半径_km"]
d = sc_[(sc_["半径"] - ref_r).abs() < 1e-9].sort_values("线路年成本")
d = d[d["线路年成本"] <= d.loc[d["共享线路数"] == 0, "线路年成本"].min()]
L = [r"\begin{tabular}{L{4.43cm}*{" + str(len(d)) + r"}{C{1.18cm}}}", r"\toprule",
     "每条线路的年调拨成本/万元 & " + " & ".join(f"{v:.0f}" for v in d["线路年成本"]) + r" \\", r"\midrule",
     "折合每日/元 & " + " & ".join(f"{v:.0f}" for v in d["每线路每日成本_元"]) + r" \\",
     "启用线路/条 & " + " & ".join(str(int(v)) for v in d["共享线路数"]) + r" \\",
     "采购台数 & " + " & ".join(str(int(v)) for v in d["台数"]) + r" \\",
     "净现值较方案 N 的增益/万元 & " + " & ".join(f"{v:.1f}" for v in d["净现值增益"]) + r" \\",
     r"\bottomrule", r"\end{tabular}"]
write("tab_sharing_cost.tex", L)

# ---------- 附表：随机规划各节点的购置预案 ----------
sp = rd("q4_sp_plan.csv")
nd = rd("q4_sp_nodes.csv").set_index("节点")
L = [r"\begin{tabular}{C{0.9cm}C{2.5cm}C{1.5cm}C{1.5cm}L{8.3cm}}", r"\toprule",
     r"年份 & 任务量系数路径 & 到达概率 & 购置台数 & 购置内容 \\", r"\midrule"]
for n, r in nd.iterrows():
    buy = sp[sp["节点"] == n]
    if int(r["年份"]) == 2027:                                   # 首批按型号汇总，逐站明细见逐站清单
        byp = buy.groupby("型号")["台数"].sum().sort_values(ascending=False)
        txt = "、".join(f"{k} $\\times$ {int(v)}" for k, v in byp.items()) + f"（{buy['站点'].nunique()} 个站点）"
    else:
        txt = "；".join(f"{a_['站点']}：{a_['型号']} $\\times$ {int(a_['台数'])}" for _, a_ in buy.iterrows()) or "不购置"
    path, m = [], n
    while m >= 0:
        path.append(nd.at[m, "任务量系数"]); m = int(nd.at[m, "父节点"])
    L.append(" & ".join([str(int(r["年份"])), "→".join(f"{g:.1f}" for g in path[::-1]), f"{r['到达概率']:.4g}",
                         str(int(buy["台数"].sum())), txt]) + r" \\")
L += [r"\bottomrule", r"\end{tabular}"]
write("tab_sp_plan.tex", L)

# ---------- 图件按论文编号复制 ----------
FIGMAP = {"fig_overview": "fig01", "fig_q1_products": "fig02", "fig_q1_demand": "fig03", "fig_q1_funnel": "fig04",
          "fig_q2_weights": "fig05", "fig_q2_rank": "fig06", "fig_q3_method": "fig07", "fig_q3_pareto": "fig08",
          "fig_q3_pref": "fig09", "fig_q3_deploy": "fig10", "fig_q4_sens": "fig11", "fig_q4_wait": "fig12",
          "fig_q4_tree": "fig13", "fig_q1_matrix": "figA1"}                 # 正文图 1—13，附录图 A1
for src, dst in FIGMAP.items():
    shutil.copyfile(os.path.join(FIG, src + ".pdf"), os.path.join(PAPER, "figures", dst + ".pdf"))
print("tables:", sorted(os.listdir(TAB)), "figures:", len(FIGMAP))
