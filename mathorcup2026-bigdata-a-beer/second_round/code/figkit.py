"""论文图的统一视觉系统（纯 matplotlib）：配色与语义、字号、面板标题、卡片与箭头、极坐标小工具、感官属性的中文名与分区。

配色语义（全文一致）：珊瑚 = 低/无醇啤酒或“高于参照”；灰蓝 = 全醇孪生（参照）或“低于参照”；青绿 = 本文方法 / 化合物模态；
紫灰 = 备选参照、对照方法 / 评分规范模态；灰阶 = 背景总体与次要对照。所有图按版心宽 16.0 cm 定稿，保存时不裁边，
因此插入论文后的字号就是这里设定的字号。"""

import os
import numpy as np
import matplotlib as mpl, matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

W_FULL = 6.30  # 版心宽（英寸）：A4，左右边距 2.5 cm
INK, GREY, MID, LIGHT, PANEL = "#26323D", "#7C8793", "#AEB7C0", "#DFE4E9", "#F4F6F8"
TEAL, SLATE, MAUVE, CORAL, AMBER = "#2F9C8E", "#4C6C92", "#9C8CB6", "#CC6B60", "#D9A441"
TEAL_L, SLATE_L, MAUVE_L, CORAL_L, AMBER_L = "#CBE7E2", "#D3DCE8", "#E2DCEC", "#F3D6D2", "#F4E4C3"
FS, FS_S, FS_T = 8.0, 7.2, 6.5  # 基本字号、次级字号、最小字号（磅）


def style():
    """设定统一样式；先回到 matplotlib 默认值，使图的外观不依赖此前的会话状态。"""
    from matplotlib import font_manager as fm

    have = {f.name for f in fm.fontManager.ttflist}
    cands = ["Noto Sans CJK SC", "Source Han Sans SC", "Source Han Sans CN", "Microsoft YaHei", "SimHei", "PingFang SC", "WenQuanYi Zen Hei"]
    cjk = next((c for c in cands if c in have), None)
    if cjk is None:
        print("警告：没有找到中文字体，图中的中文将无法显示；请安装 Noto Sans CJK SC（思源黑体）")
    import logging

    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)  # 回退字体没有细体/中等字重时不逐条告警
    mpl.rcdefaults()
    mpl.rcParams.update(
        {
            "font.family": [cjk, "DejaVu Sans"] if cjk else ["DejaVu Sans"],
            "font.size": FS,
            "axes.titlesize": FS,
            "axes.labelsize": FS,
            "legend.fontsize": FS_S,
            "xtick.labelsize": FS_S,
            "ytick.labelsize": FS_S,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.edgecolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "axes.unicode_minus": True,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "lines.linewidth": 1.2,
            "lines.solid_capstyle": "round",
            "patch.linewidth": 0.6,
            "hatch.linewidth": 0.5,
            "legend.frameon": False,
            "legend.handlelength": 1.4,
            "figure.dpi": 150,
            "savefig.dpi": 600,
            "savefig.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def blend(c, f, to="#FFFFFF"):
    """把颜色 c 向 to 混合 f（0 = 原色，1 = to）。"""
    a, b = np.array(to_rgb(c)), np.array(to_rgb(to))
    return tuple(a + (b - a) * f)


def cmap_div():
    """发散色标：灰蓝（低于参照）— 白 — 珊瑚（高于参照）。"""
    return LinearSegmentedColormap.from_list("slate_coral", [blend(SLATE, 0.35, "#000000"), SLATE, SLATE_L, "#FAFAFA", CORAL_L, CORAL, blend(CORAL, 0.35, "#000000")])


def cmap_seq(c=TEAL):
    """单色顺序色标：近白 → c → 深色。"""
    return LinearSegmentedColormap.from_list("seq", ["#FBFCFC", blend(c, 0.6), c, blend(c, 0.4, "#000000")])


def panel(ax, letter, title="", dx=0.0, dy=5.0, fig=None, xy=None):
    """面板标签：粗体字母 + 短标题。默认放在坐标区左上角之外（偏移单位为磅）；给出 xy 时按图坐标定位。"""
    from matplotlib.transforms import ScaledTranslation

    f = fig or ax.figure
    if xy is not None:
        base, x, y = f.transFigure, xy[0], xy[1]
    else:
        base, x, y = ax.transAxes + ScaledTranslation(dx / 72, dy / 72, f.dpi_scale_trans), 0, 1
    f.text(x, y, letter, transform=base, fontsize=FS + 1.5, fontweight="bold", va="bottom", ha="left")
    f.text(x, y, title, transform=base + ScaledTranslation(11 / 72, 0.4 / 72, f.dpi_scale_trans), fontsize=FS + 0.5, va="bottom", ha="left")


def card(ax, x, y, w, h, fc=PANEL, ec="none", lw=0.6, r=0.012, z=1, **kw):
    """圆角卡片（坐标区数据坐标）。"""
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, zorder=z, mutation_aspect=kw.pop("aspect", 1.0), **kw)
    ax.add_patch(p)
    return p


def arrow(ax, p0, p1, color=MID, lw=0.8, ms=6.0, rad=0.0, z=3, style="-|>", shrinkA=0, shrinkB=0, **kw):
    a = FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=ms, color=color, lw=lw, connectionstyle=f"arc3,rad={rad}", zorder=z, shrinkA=shrinkA, shrinkB=shrinkB, **kw)
    ax.add_patch(a)
    return a


def bare(ax):
    """去掉坐标区的全部边框与刻度（示意图、卡片用）。"""
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    return ax


def polar_text(ax, theta, r, s, **kw):
    """极坐标上沿径向排字：文字始终正向可读（左半圈翻转 180°）。theta 为弧度（数学方向，0 在右）。"""
    deg = np.degrees(theta) % 360
    flip = 90 < deg < 270
    ax.text(theta, r, s, rotation=deg + (180 if flip else 0), rotation_mode="anchor", ha="right" if flip else "left", va="center", **kw)


def arc_text(ax, theta, r, s, **kw):
    """极坐标上沿切向排字（外圈分区名）：上半圈正排，下半圈倒转，保证可读。"""
    deg = np.degrees(theta) % 360
    rot = deg - 90 if deg <= 180 else deg + 90
    ax.text(theta, r, s, rotation=rot, rotation_mode="anchor", ha="center", va="center", **kw)


def repel(y, gap):
    """一维标签防重叠：保持次序，把相邻标签至少拉开 gap。"""
    o = np.argsort(y)
    out = np.array(y, float)[o]
    for _ in range(300):
        moved = False
        for i in range(1, len(out)):
            d = out[i] - out[i - 1]
            if d < gap - 1e-12:
                s = (gap - d) / 2
                out[i - 1] -= s
                out[i] += s
                moved = True
        if not moved:
            break
    res = np.empty_like(out)
    res[o] = out
    return res


def save(fig, out):
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out)
    return fig


# ---------------------------------------------------------------- 感官属性：中文名与评分卡分区
_FAM = {"malt": "麦芽", "hops": "酒花", "esters": "酯"}
_SUB = {
    "all": "总体",
    "grain": "谷物",
    "bread": "面包",
    "cara": "焦糖",
    "burn": "焦烤",
    "citrus": "柑橘",
    "tropical": "热带果",
    "noble": "贵族",
    "woody": "木质",
    "ethac": "溶剂",
    "isoaa": "香蕉",
    "flower": "花香",
    "fruity": "果香",
}
PLAIN_CN = {
    "body": "酒体",
    "bitternes": "苦味",
    "co2": "杀口感",
    "aftertaste": "余味",
    "alcohol": "酒精感",
    "sweetness": "甜味",
    "acidity": "酸味",
    "metallic": "金属味",
    "orange": "橙皮",
    "coriander": "芫荽",
    "clove": "丁香",
    "lactic": "乳酸味",
    "acetic": "乙酸味",
    "barnyard": "马厩味",
    "overall": "综合评价",
    "dms": "DMS",
    "t2n": "纸板味",
    "diacetyl": "双乙酰",
    "X4vg": "4VG",
    "stale_hops": "陈酒花",
}
SECTORS = [  # 评分卡分区：名称、颜色、成员判定
    ("香气·麦芽", SLATE, lambda a: a.startswith("A_malt")),
    ("香气·酒花", TEAL, lambda a: a.startswith("A_hops")),
    ("香气·酯", MAUVE, lambda a: a.startswith("A_esters")),
    ("口味·麦芽", SLATE, lambda a: a.startswith("F_malt")),
    ("口味·酒花", TEAL, lambda a: a.startswith("F_hops")),
    ("口味·酯", MAUVE, lambda a: a.startswith("F_esters")),
    ("口感与基本味", CORAL, lambda a: a in ("body", "alcohol", "bitternes", "sweetness", "co2", "acidity", "aftertaste")),
    ("香料与酸类", AMBER, lambda a: a in ("orange", "coriander", "clove", "lactic", "acetic", "barnyard")),
    ("缺陷风味", GREY, lambda a: a in ("dms", "t2n", "metallic", "diacetyl", "X4vg", "stale_hops")),
    ("综合", INK, lambda a: a == "overall"),
]


def attr_cn(a, short=False):
    """感官属性中文名。short=True 时子项只给子名（配合分区名使用）。"""
    if a in PLAIN_CN:
        return PLAIN_CN[a]
    pre, fam, sub = a.split("_")
    if short:
        return _SUB[sub]
    tail = "香" if pre == "A" else "味"
    return (_FAM[fam] + tail) if sub == "all" else (_SUB[sub] + _FAM[fam] + tail)


def sector_of(a):
    for i, (name, col, test) in enumerate(SECTORS):
        if test(a):
            return i
    raise KeyError(a)
