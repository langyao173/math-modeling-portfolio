"""把主要计算结果整理成一个 Excel 工作簿（结果数据集），便于不运行代码直接查阅。只读取结果文件，不重新计算。
内容：问题一的化合物偏移、感官差距、分解、调控抓手与逐酒指纹；问题二的指标汇总、方法对照、逐属性与逐风格结果，
以及第 1 次重复交叉验证下 250 款酒在四档缺失率下的留出预测（风格判定与候选集合、缺陷概率及其区间、50 项感官评分及其 90% 区间）。
用法： python code/export_results.py        →  支撑材料根目录下的 MCB2600347_计算结果.xlsx"""

import os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fs_common as fc, q2_eval
from make_paper_assets_extra import attr_cn

SCEN = {
    "mcar00": "完整（0%）",
    "mcar30": "随机缺失 30%",
    "mcar50": "随机缺失 50%",
    "mcar70": "随机缺失 70%",
    "blk_calibrated70": "只测定标表 70 项",
    "blk_routine23": "只测 23 项常规指标",
    "blk_no_hops": "未测酒花香气物",
    "blk_no_yeast": "未测酵母代谢物",
    "blk_no_hops_spices": "未测酒花与香料",
}
METHOD = {
    "@d0": "相关结构补全（本文）",
    "@unmatched": "相关结构补全 + 常规校准",
    "@knn_z": "K 近邻，正态分数空间",
    "@iter_z": "迭代回归，正态分数空间",
    "@knn": "K 近邻，附件 1 原值",
    "@iter": "迭代回归，附件 1 原值",
    "@median": "中位数",
}
YES = {True: "是", False: "否"}


def q1_sheets(res="q1"):
    T = pd.read_csv(f"{res}/shift_table.csv", index_col=0)
    T = T[T.group != "内标"].sort_values("gap_z")
    a = pd.DataFrame(
        {
            "字段名": T.index,
            "中文名": [fc.CHEM_CN.get(i, "") for i in T.index],
            "英文名": T.name.values,
            "功能组": T.group.values,
            "参与匹配": [YES[bool(x)] for x in T.matched_on.values],
            "偏移（全醇标准差）": T.gap_z.values,
            "安慰剂标准差": T.placebo_sd.values,
            "置换 p": T.p_placebo.values,
            "BH 校正 q": T.q_placebo.values,
            "同号款数（共 8）": T.n_same_sign.values,
            "相对 Blond+Pils 的 Hedges g": T.g_blond_pils.values,
            "Blond+Pils 对比 q": T.q_blond_pils.values,
            "系统性偏移": [YES[bool(x)] for x in T.systematic.values],
            "浓度比（低/无醇÷孪生）": T.ratio_phys.values,
            "低/无醇中位数": T.lna_median_phys.values,
            "孪生中位数": T.twin_median_phys.values,
            "单位": T.unit.values,
        }
    )
    S = pd.read_csv(f"{res}/sensory_gap.csv", index_col=0).sort_values("gap_std")
    b = pd.DataFrame(
        {
            "属性": S.index,
            "中文名": [attr_cn(i) for i in S.index],
            "标准化差距（低/无醇−孪生）": S.gap_std.values,
            "置换 p": S.p_placebo.values,
            "BH 校正 q": S.q_placebo.values,
            "同号款数（共 8）": S.n_same_sign.values,
            "相对 Blond+Pils 的 Hedges g": S.g_blond_pils.values,
            "Blond+Pils 对比 q": S.q_blond_pils.values,
            "低/无醇卡面均分": S.lna_raw06.values,
            "孪生卡面均分": S.twin_raw06.values,
            "卡面差距": S.gap_raw06.values,
            "稳健缺陷": [YES[bool(x)] for x in S.robust.values],
        }
    )
    D = pd.read_csv(f"{res}/decomp_summary_twin.csv")
    keep = [c for c in D.columns if c in ("attribute", "observed_gap", "explained_log", "explained_log_lo", "explained_log_hi", "explained_phys", "E_log", "F_log", "R_log", "E_min", "E_max", "F_last_log", "F_last_log_lo", "F_last_log_hi", "unexplained_log", "p_unexplained_log")]
    c = D[keep].copy()
    c.insert(1, "中文名", [attr_cn(i) for i in c.attribute])
    c = c.rename(
        columns={
            "attribute": "属性",
            "observed_gap": "实测差距（孪生−低/无醇）",
            "explained_log": "已解释（对数尺度）",
            "explained_log_lo": "已解释 95% 下界",
            "explained_log_hi": "已解释 95% 上界",
            "explained_phys": "已解释（物理尺度）",
            "E_log": "乙醇与热量块",
            "F_log": "其余发酵副产物块",
            "R_log": "原料与工艺块",
            "E_min": "乙醇份额下界",
            "E_max": "乙醇份额上界",
            "F_last_log": "副产物最后进入",
            "F_last_log_lo": "副产物最后进入 95% 下界",
            "F_last_log_hi": "副产物最后进入 95% 上界",
            "unexplained_log": "未解释",
            "p_unexplained_log": "未解释的置换 p",
        }
    )
    L = pd.read_csv(f"{res}/design_levers.csv")
    d = pd.DataFrame(
        {
            "抓手（功能组）": L.lever.values,
            "显著偏移成员数": L.n_members.values,
            "可上调": [YES[bool(x)] for x in L.allowed.values],
            "综合收益（联合估计）": L.gain_joint_log.values,
            "95% 下界": L.gain_lo.values,
            "95% 上界": L.gain_hi.values,
            "综合收益（物理尺度）": L.gain_joint_phys.values,
            "综合收益（乙醇先进入的悲观口径）": L.gain_Efirst_phys.values,
            "对综合评价的预测变化": L.d_overall.values,
            "对酒体的预测变化": L.d_body.values,
            "对余味的预测变化": L.d_aftertaste.values,
            "成员": L.members.values,
            "说明": L.note.values,
        }
    )
    F = pd.read_csv(f"{res}/process_fingerprint.csv")
    W = pd.read_csv(f"{res}/within_lna_association.csv")
    return {"Q1_化合物偏移": a, "Q1_感官差距": b, "Q1_分解": c, "Q1_调控抓手": d, "Q1_逐酒指纹": F, "Q1_组内剂量反应": W}


def q2_summary(res="q2"):
    M = pd.read_csv(f"{res}/main_summary.csv").set_index("group")
    cols = {
        "miss_rate": "实际缺失率",
        "info": "信息保留率",
        "r2_t40": "感官 R²（40 项）",
        "r2_all50": "感官 R²（50 项）",
        "rmse_t40": "感官 RMSE",
        "degr_r2_t40": "R² 退化率",
        "degr_rmse_t40": "RMSE 增加比例",
        "acc": "风格准确率",
        "top3": "前三命中率",
        "f1_macro": "宏 F1",
        "degr_acc": "准确率退化率",
        "fault_auc": "缺陷 AUC",
        "degr_fault_auc": "AUC 退化率",
        "fault_brier": "缺陷 Brier 分数",
        "fault_ece": "期望校准误差",
        "cover_t40": "区间覆盖率（名义 90%）",
        "cover_min_attr": "最差属性覆盖率",
        "width_t40": "区间平均宽度",
        "set_cover": "风格预测集覆盖率",
        "set_size": "风格预测集大小",
    }
    a = M.loc[list(SCEN), list(cols)].rename(columns=cols)
    a.insert(0, "情景", [SCEN[g] for g in a.index])
    I = pd.read_csv(f"{res}/imp_summary.csv").set_index("group")
    rows = []
    for rate in (30, 50, 70):
        for suf, name in METHOD.items():
            g = f"mcar{rate}{suf}"
            if g in I.index:
                r = I.loc[g]
                rows.append(
                    {
                        "缺失率（%）": rate,
                        "缺失项处理方式": name,
                        "感官 R²（40 项）": r.r2_t40,
                        "R² 退化率": r.degr_r2_t40,
                        "风格准确率": r.acc,
                        "准确率退化率": r.degr_acc,
                        "缺陷 AUC": r.fault_auc,
                        "区间覆盖率": r.cover_t40,
                        "最差属性覆盖率": r.cover_min_attr,
                    }
                )
    b = pd.DataFrame(rows)
    A = pd.read_csv(f"{res}/main_detail_attr.csv")
    A = A[A.group.isin(["mcar00", "mcar70"])]
    c = A.pivot(index="attribute", columns="group", values=["r2", "rmse", "cover", "width"])
    c.columns = [f"{ {'r2': 'R²', 'rmse': 'RMSE', 'cover': '覆盖率', 'width': '区间宽度'}[m]}（{'完整' if g == 'mcar00' else '缺失 70%'}）" for m, g in c.columns]
    in40 = A.drop_duplicates("attribute").set_index("attribute").in_40
    c.insert(0, "属于 40 项主集合", [YES[bool(in40[i])] for i in c.index])
    c.insert(0, "中文名", [attr_cn(i) for i in c.index])
    c = c.reset_index().rename(columns={"attribute": "属性"})
    St = pd.read_csv(f"{res}/main_detail_style.csv")
    St = St[St.group.isin(["mcar00", "mcar70"])]
    d = St.pivot(index="style", columns="group", values=["recall", "in_set", "set_size"])
    d.columns = [f"{ {'recall': '召回率', 'in_set': '入集率', 'set_size': '预测集大小'}[m]}（{'完整' if g == 'mcar00' else '缺失 70%'}）" for m, g in d.columns]
    d.insert(0, "款数", St.drop_duplicates("style").set_index("style").n.reindex(d.index).values)
    d = d.reset_index().rename(columns={"style": "风格"}).sort_values("款数", ascending=False)
    return {"Q2_指标汇总": a.reset_index(drop=True), "Q2_方法对照": b, "Q2_逐属性": c, "Q2_逐风格": d}


def q2_oof(res="q2", tag="main", rep=0):
    """第 rep+1 次重复的 5 折留出预测，拼成 250 款酒；缺失情景取每档的第一次抽样"""
    P = q2_eval.prepare()
    n, sens, styles = len(P["Y"]), P["sens"], np.array(P["styles"])
    parts = [np.load(f"{res}/pred/{tag}_r{rep}f{f}.npz") for f in range(5)]
    beer = P["D"]["X"].beer.values.astype(int)
    out = {}
    for rate, name in ((0, "mcar00"), (30, "mcar30_d0"), (50, "mcar50_d0"), (70, "mcar70_d0")):
        arr = {k: None for k in ("pred", "lo", "hi", "pstyle", "sset", "pfault", "p0", "p1", "info", "nmiss")}
        for z in parts:
            te = z["te"]
            for k in arr:
                v = z[f"{name}|{k}"]
                if arr[k] is None:
                    arr[k] = np.zeros((n,) + v.shape[1:], dtype=v.dtype)
                arr[k][te] = v
        top = arr["pstyle"].argmax(1)
        base = pd.DataFrame(
            {
                "酒号": beer,
                "真实风格": styles[P["code"]],
                "缺失项数": arr["nmiss"].astype(int),
                "信息保留率": np.round(arr["info"], 4),
                "判定风格": styles[top],
                "判定概率": np.round(arr["pstyle"].max(1), 4),
                "判定正确": [YES[bool(x)] for x in top == P["code"]],
                "90% 候选集合": ["；".join(styles[r]) for r in arr["sset"].astype(bool)],
                "候选集合大小": arr["sset"].sum(1).astype(int),
                "真实风格入集": [YES[bool(x)] for x in arr["sset"].astype(bool)[np.arange(n), P["code"]]],
                "缺陷概率": np.round(arr["pfault"][:, 0], 4),
                "概率区间下界": np.round(arr["p0"][:, 0], 4),
                "概率区间上界": np.round(arr["p1"][:, 0], 4),
                "实际发生缺陷事件": [YES[bool(x)] for x in P["E"][:, 0] > 0],
            }
        )
        out[f"Q2_预测_缺失{rate}"] = pd.concat([base, pd.DataFrame(np.round(arr["pred"], 4), columns=sens)], axis=1)
        out[f"Q2_区间下界_缺失{rate}"] = pd.concat([base[["酒号"]], pd.DataFrame(np.round(arr["lo"], 4), columns=sens)], axis=1)
        out[f"Q2_区间上界_缺失{rate}"] = pd.concat([base[["酒号"]], pd.DataFrame(np.round(arr["hi"], 4), columns=sens)], axis=1)
    names = pd.DataFrame({"属性（附件 4 字段名）": sens, "中文名": [attr_cn(a) for a in sens], "属于 40 项主集合": [YES[a in P["t40"]] for a in sens]})
    return out, names


NOTE = [
    ("本工作簿", "由 code/export_results.py 从结果文件生成，不含手工填写的数字；各表与论文的图表一一对应，可据此核对。"),
    ("Q1_化合物偏移", "230 个化合物相对全醇孪生的偏移。偏移 = 低/无醇减孪生，单位为全醇啤酒在统一 log10 尺度上的标准差；浓度比为 8 款酒各自与其孪生之比的几何平均（仅定标字段）。"),
    ("Q1_感官差距", "50 项感官属性的差距。标准化差距在附件 4 的量纲上；卡面均分为评分卡 0–6 分的均值。稳健缺陷 = 相对孪生与相对 Blond+Pils 均显著且方向一致。"),
    ("Q1_分解", "感官差距（孪生减低/无醇）按全醇啤酒的岭回归分解到三块；乙醇份额上下界为进入次序与尺度各口径下的最小、最大值。"),
    ("Q1_调控抓手", "把某功能组中显著偏移的成员恢复到孪生水平后，六项目标缺陷被弥合比例的平均；区间为 500 次自助重抽样的 95% 区间。"),
    ("Q1_逐酒指纹", "8 款低/无醇啤酒各自与其孪生的浓度比及感官差距（该酒减孪生）。"),
    ("Q1_组内剂量反应", "8 款酒内部感官差距对各工艺驱动量的 Spearman 秩相关与精确置换 p 值（未作多重校正，探索性）。"),
    ("Q2_指标汇总", "3 次重复 × 5 折交叉验证的留出表现；缺失只施加于测试批次。退化率 = 相对完整输入的性能损失比例。"),
    ("Q2_方法对照", "同一批模型、同一批缺失掩码下六种缺失项处理方式与常规校准的对照。"),
    ("Q2_逐属性 / Q2_逐风格", "逐属性的 R²、RMSE、区间覆盖率与宽度；逐风格的召回率与预测集入集率。"),
    ("Q2_预测_缺失0/30/50/70", "第 1 次重复交叉验证下 250 款酒的留出预测（每款酒都由未见过它的模型给出）：风格判定与 90% 候选集合、缺陷概率（主口径：卡面均分任一缺陷项 ≥1.5）及其 Venn–Abers 区间、50 项感官评分的点预测（附件 4 量纲）。缺失情景为每档缺失率的第一次随机抽样。"),
    ("Q2_区间下界 / 上界", "与上表对应的 50 项感官评分 90% CV+ 区间的下界与上界。"),
    ("属性名对照", "附件 4 的字段名、中文名，以及是否属于 40 项主评价集合。"),
]


def run(out="MCB2600347_计算结果.xlsx"):
    os.chdir(fc.ROOT)
    sheets = {"说明": pd.DataFrame(NOTE, columns=["工作表", "内容"])}
    sheets.update(q1_sheets())
    sheets.update(q2_summary())
    oof, names = q2_oof()
    sheets.update(oof)
    sheets["属性名对照"] = names
    with pd.ExcelWriter(out, engine="openpyxl") as xw:
        for name, df in sheets.items():
            df.to_excel(xw, sheet_name=name, index=False)
            ws = xw.sheets[name]
            ws.freeze_panes = "A2" if name == "说明" else "B2"
            for i, col in enumerate(df.columns):
                width = 90 if name == "说明" and i == 1 else min(46, max(8, int(1.7 * max(len(str(col)), 6))))
                ws.column_dimensions[ws.cell(row=1, column=i + 1).column_letter].width = width
    return out, {k: v.shape for k, v in sheets.items()}


if __name__ == "__main__":
    print(run())
