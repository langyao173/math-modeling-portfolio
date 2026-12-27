# -*- coding: utf-8 -*-
"""图：问题三求解方法的三个环节。(a) 站点配置的等覆盖支配剪枝（以 S019 为例）；
(b) 场景分块动态规划各步的规模；(c) 各算法种群超体积的收敛过程。"""
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import opt_core as oc
from common import RES, SCENES
from figstyle import ACCENT, EMPH, INK, INK2, INK3, SCENE_SHORT, TYPE_COLOR, W_FULL, light, save

BLUE, GREEN = TYPE_COLOR["轮式双臂"], "#2f8a5f"
Wmm, Hmm = 160.0, 76.0
fig = plt.figure(figsize=(W_FULL, W_FULL * Hmm / Wmm))

# ---------- (a) 单站配置剪枝：S019 ----------
inst = oc.build_instance()
full = oc.station_configs(inst, keep_all=True); kept = oc.station_configs(inst)
i0 = list(oc.S.index).index("S019")
ax = fig.add_axes([11.5 / Wmm, 11 / Hmm, 45 / Wmm, 57 / Hmm])
light(ax, "both")
ca = np.array([[c["cost"], c["qcover"]] for c in full[i0] if c["n"] > 0]); ck = np.array([[c["cost"], c["qcover"]] for c in kept[i0] if c["n"] > 0])
ax.scatter(ca[:, 0], ca[:, 1], s=9, color="#c4c4c4", lw=0, zorder=2)
o = np.argsort(ck[:, 0])
ax.step(ck[o, 0], np.maximum.accumulate(ck[o, 1]), where="post", color=BLUE, lw=1.0, zorder=3)
ax.scatter(ck[:, 0], ck[:, 1], s=17, color=BLUE, ec="white", lw=0.4, zorder=4)
ax.set_xlim(84, 284); ax.set_ylim(71.5, 90.5); ax.set_yticks([75, 80, 85, 90])
ax.set_xlabel("站点全周期成本 / 万元"); ax.set_ylabel("有效覆盖任务量 /（单/日）")
ax.text(280, 73.0, f"S019：{len(full[i0])} 个配置", fontsize=8, va="center", ha="right", color=INK2)
ax.text(280, 74.9, f"保留 {len(kept[i0])} 个（含不部署）", fontsize=8, va="center", ha="right", color=BLUE)
for xc, lab in [(101, "1 台"), (180, "2 台"), (262, "3 台")]:
    ax.text(xc, 89.6, lab, fontsize=7.5, va="center", ha="center", color=INK3)
fig.text(1.0 / Wmm, 72.6 / Hmm, "(a)", fontsize=10, fontweight="bold", va="center", ha="left", color=INK)

# ---------- (b) 动态规划各步的规模 ----------
ex = json.load(open(os.path.join(RES, "q3_summary.json"), encoding="utf-8"))["精确层"]
bx = fig.add_axes([76 / Wmm, 46.5 / Hmm, 81.5 / Wmm, 21.5 / Hmm])
light(bx, "y")
xs = np.arange(len(SCENES))
bx.bar(xs - 0.25, ex["各场景组合数"], width=0.23, color="#d0d0d0", lw=0, zorder=2, label="场景内全部组合")
bx.bar(xs, ex["各场景满足下限的组合数"], width=0.23, color="#9bcab2", lw=0, zorder=2, label="满足覆盖率下限")
bx.bar(xs + 0.25, ex["各场景标号数"], width=0.23, color=GREEN, lw=0, zorder=2, label="三目标非支配（标号）")
bx.plot(xs, ex["逐步合并后的前沿规模"], color=ACCENT, lw=1.1, marker="o", ms=3.2, mec="white", mew=0.5, zorder=4, label="逐场景合并后的前沿")
for x, v in zip(xs, ex["逐步合并后的前沿规模"]):
    bx.text(x, v * 1.55, str(v), fontsize=6.8, color=ACCENT, ha="center", va="bottom")
bx.set_yscale("log"); bx.set_ylim(0.8, 6e5)
bx.set_yticks([1, 10, 100, 1000, 10000, 100000]); bx.set_yticklabels(["1", "10", "$10^2$", "$10^3$", "$10^4$", "$10^5$"], fontsize=7.5); bx.minorticks_off()
bx.set_xticks(xs); bx.set_xticklabels([SCENE_SHORT[s] for s in SCENES], fontsize=7.8); bx.tick_params(axis="x", length=0)
bx.set_xlim(-0.55, len(SCENES) - 0.45)
bx.legend(loc="upper right", bbox_to_anchor=(1.01, 1.08), ncol=2, fontsize=6.6, handlelength=1.2, columnspacing=1.0, handletextpad=0.45, borderaxespad=0.2, labelspacing=0.25)
fig.text(63.5 / Wmm, 72.6 / Hmm, "(b)", fontsize=10, fontweight="bold", va="center", ha="left", color=INK)

# ---------- (c) 收敛过程 ----------
hv = pd.read_csv(os.path.join(RES, "q3_hv_history.csv"), encoding="utf-8-sig")
cx = fig.add_axes([76 / Wmm, 11 / Hmm, 64 / Wmm, 26.5 / Hmm])
light(cx, "y")
gen = hv["代"].values
STY = [("朴素编码", "#b08a4f", (0, (4, 2)), 0.9), ("不剪枝", "#b08a4f", "-", 0.9), ("MOEA/D", "#9c86bf", "-", 0.9), ("RVEA", "#9c86bf", (0, (4, 2)), 0.9),
       ("SPEA2", "#8a8a8a", (0, (1, 1.5)), 1.0), ("NSGA-II", "#5c5c5c", (0, (4, 2)), 1.0), ("本文算法", BLUE, "-", 1.5)]
for nm, c, ls, lw in STY:
    m = hv[f"{nm}|mean"].values
    cx.plot(gen, m, color=c, lw=lw, ls=ls, zorder=4 if nm == "本文算法" else 3)
    if nm in ("本文算法", "不剪枝", "朴素编码"):
        sd = hv[f"{nm}|std"].values
        cx.fill_between(gen, m - sd, m + sd, color=c, alpha=0.15, lw=0, zorder=2)
cx.set_xscale("log"); cx.set_xlim(1, 200); cx.set_ylim(0.495, 0.645)
cx.set_xticks([1, 2, 5, 10, 20, 50, 100, 200]); cx.set_xticklabels(["1", "2", "5", "10", "20", "50", "100", "200"]); cx.minorticks_off()
cx.set_yticks([0.50, 0.55, 0.60]); cx.set_xlabel("进化代数"); cx.set_ylabel("种群超体积")
end = {nm: hv[f"{nm}|mean"].values[-1] for nm, *_ in STY}
ypos = {"本文算法": 0.645, "NSGA-II": 0.632, "SPEA2": 0.619, "RVEA": 0.606, "MOEA/D": 0.593, "朴素编码": end["朴素编码"] - 0.002, "不剪枝": end["不剪枝"] - 0.004}
for nm, c, ls, lw in STY:
    cx.plot([212, 226], [ypos[nm]] * 2, color=c, lw=lw, ls=ls, clip_on=False)
    cx.text(232, ypos[nm], nm, fontsize=7.0, color=c if nm != "本文算法" else BLUE, ha="left", va="center", clip_on=False,
            **(EMPH if nm == "本文算法" else {}))
fig.text(63.5 / Wmm, 40.0 / Hmm, "(c)", fontsize=10, fontweight="bold", va="center", ha="left", color=INK)
save(fig, "fig_q3_method")
print({k: round(v, 4) for k, v in end.items()})
