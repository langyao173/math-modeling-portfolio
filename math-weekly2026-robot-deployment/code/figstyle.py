# -*- coding: utf-8 -*-
"""全文图件的统一样式：字体、字号、配色与常用小工具。"""
import logging
import os

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

from common import FIG

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)   # 宋体没有粗体字重，回退时不必逐次提示

# 中文宋体 + 西文 Times New Roman，逐字形回退；公式用 STIX
for _f in fm.findSystemFonts():
    try:
        if any(k in os.path.basename(_f).lower() for k in ("simsun", "times", "simhei", "simkai")):
            fm.fontManager.addfont(_f)
    except Exception:
        pass
mpl.rcParams.update({
    "font.family": ["Times New Roman", "SimSun"],
    "mathtext.fontset": "stix",
    "axes.unicode_minus": True,
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9.5,
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.5,
    "axes.linewidth": 0.7, "xtick.major.width": 0.7, "ytick.major.width": 0.7,
    "xtick.major.size": 3, "ytick.major.size": 3, "xtick.direction": "out", "ytick.direction": "out",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": False, "legend.frameon": False,
    "lines.linewidth": 1.4, "patch.linewidth": 0.6,
    "figure.dpi": 150, "savefig.dpi": 600, "pdf.fonttype": 42, "ps.fonttype": 42,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
})

W_FULL = 16.0 / 2.54          # 版心宽 16 cm

INK, INK2, INK3 = "#1a1a1a", "#555555", "#8c8c8c"
LINE, FILL, PAPER = "#c9c9c9", "#efefef", "#ffffff"
ACCENT = "#c8322b"            # 推荐方案专用强调色

# 机型配色（经色觉缺陷可辨性检验），全篇固定
TYPE_COLOR = {"轮式双臂": "#2f6db5", "履带特种": "#d9642c", "四足": "#4c9f70", "双足人形": "#a8497e", "轮式单臂": "#d4a72c"}
TYPE_MARK = {"轮式双臂": "o", "履带特种": "s", "四足": "^", "双足人形": "D", "轮式单臂": "v"}
TYPE_ORDER = ["双足人形", "轮式双臂", "四足", "轮式单臂", "履带特种"]
CLUSTER_COLOR = {"旗舰型": "#1f3f6e", "性价比主力": "#7fa3c7", "特种专用": "#d9642c"}
# 危险等级：单色相由浅到深
HAZ_COLOR = {"R1": "#f1dcc9", "R2": "#e6b58f", "R3": "#d98a5b", "R4": "#bd5a35", "R5": "#8c3418"}
SCENE_SHORT = {"工业巡检": "巡检", "酒店商超服务": "商超", "养老陪护": "养老", "医疗辅助": "医疗",
               "政务接待": "政务", "应急救援": "应急", "科普教育": "科普"}


EMPH = dict(family=["Times New Roman", "SimHei"])     # 强调用：西文 Times、中文黑体


def panel(ax, tag, x=-0.02, y=1.04, **kw):
    """子图编号。"""
    ax.text(x, y, tag, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="right", color=INK, **kw)


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".pdf"))
    fig.savefig(os.path.join(FIG, name + ".png"), dpi=300)
    plt.close(fig)


def light(ax, axis="y"):
    """浅色参考线（只在需要读数的方向）。"""
    ax.grid(axis=axis, color="#e6e6e6", lw=0.6, zorder=0)
    ax.set_axisbelow(True)
