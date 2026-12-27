"""复赛公共模块：数据读入、目标集合定义、基于附件2相关结构的高斯Copula填补、缺失掩码。"""

import os, re, numpy as np, pandas as pd
from scipy.stats import norm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # 支撑材料根目录（code/ 的上一级）
DATA = os.environ.get("MC_ATTACH_DIR", os.path.join(ROOT, "data", "附件"))  # 官方附件 1.csv … 8.xlsx
DERIVED = os.path.join(ROOT, "data", "derived")  # 由附件与公开数据整理出的输入（见 build_inputs.py 与 README）
PUBLIC = os.path.join(ROOT, "data", "public")  # 原研究公开的逐人评审记录（Zenodo 10.5281/zenodo.23624915，CC BY 4.0）
FAULTS = ["dms", "diacetyl", "X4vg", "t2n", "stale_hops"]
# 论文图表中用到的化合物中文名（字段名 -> 中文名）；未列出的化合物沿用附件 8 的英文名
CHEM_CN = {
    "ethanol..v.v.": "乙醇",
    "ethyl_acetate": "乙酸乙酯",
    "ethyl_hexanoate": "己酸乙酯",
    "glycerol": "甘油",
    "ethyl_octanoate": "辛酸乙酯",
    "ethyl.phenylacetate": "苯乙酸乙酯",
    "esters_sum": "酯类总量",
    "acetaldehyde": "乙醛",
    "isobutyl_acetate": "乙酸异丁酯",
    "kcalperc": "热量",
    "X4.methoxysalicylaldehyde": "4-甲氧基水杨醛",
    "isoamyl_alcohol": "异戊醇",
    "isobutanol": "异丁醇",
    "isopentyl.formate": "甲酸异戊酯",
    "X2.methyl.1.butanol": "2-甲基-1-丁醇",
    "sulfur_sum": "硫化物总量",
    "DMS": "二甲基硫",
    "MeSH": "甲硫醇",
    "hydroxy.methyl.furfural": "5-羟甲基糠醛",
    "ethyl_decanoate": "癸酸乙酯",
    "DES": "二乙基硫",
    "ethyl.5.methylhexanoate": "5-甲基己酸乙酯",
    "X1.propanol": "正丙醇",
    "isopentyl_acetate": "乙酸异戊酯",
    "trans.dihydro.alpha.terpinyl.acetate": "反式二氢-α-乙酸松油酯",
    "ethyl.benzoate": "苯甲酸乙酯",
    "X2Z.6E.farnesal": "(Z,E)-金合欢醛",
    "X.E..ortho.methoxy.cinnamaldehyde": "反式邻甲氧基肉桂醛",
    "phenethyl_acetate": "乙酸苯乙酯",
    "lactic_acid.mg.L.": "乳酸",
    "geosmin": "土臭素",
    "pH": "pH",
    "GFS": "残糖",
    "X2.furanmethanol": "糠醇",
    "ortho.cresol": "邻甲酚",
    "X3.methyl.2.hexanol": "3-甲基-2-己醇",
    "bitterness": "苦味值",
    "iron": "铁",
    "acids_sum": "有机酸总量",
    "linalool": "芳樟醇",
    "terpinen.4.ol": "4-萜品醇",
    "aroma_hops_sum": "酒花香气物总量",
    "eucalyptol": "桉叶油醇",
    "X2.3.butanedione": "双乙酰",
    "X4VG": "4-乙烯基愈创木酚",
    "color.EBC.": "色度",
    "protein.g.L.": "蛋白",
    "betaglucan.mg.L.": "β-葡聚糖",
    "ammonia.mg.L.": "氨",
    "CO2.PSI.": "二氧化碳",
    "SO2.mg.L.": "二氧化硫",
    "unfermentables": "不可发酵物",
    "acetic_acid.g.L.": "乙酸",
    "H2S": "硫化氢",
    "X3.methylbutanal": "3-甲基丁醛",
    "X.E..2.nonenal": "反-2-壬烯醛",
    "ethyl.isobutyrate": "异丁酸乙酯",
    "ethyl.butyrate": "丁酸乙酯",
    "ethyl.nicotinate": "烟酸乙酯",
    "n.hexanol": "正己醇",
    "X3Z.hexenol": "顺-3-己烯醇",
    "styrene": "苯乙烯",
    "citronellol": "香茅醇",
    "Z.nerolidol": "橙花叔醇",
    "geraniol": "香叶醇",
    "eugenol": "丁香酚",
    "X2.methyltetrahydrofuran.3.one": "2-甲基四氢呋喃-3-酮",
    "hexyl.acetate": "乙酸己酯",
    "furfural": "糠醛",
    "X5.methylfurfural": "5-甲基糠醛",
    "X1.alpha.terpineol": "α-松油醇",
    "E.caryophyllene": "石竹烯",
    "alpha.humulene": "α-葎草烯",
}
META = ("beer", "beer_id", "tasting_category_fine")


def load(data=DATA, derived=DERIVED):
    X = pd.read_csv(f"{data}/1.csv")
    Y = pd.read_csv(f"{data}/4.csv")
    assert (X.beer.values == Y.beer.values).all()
    chem = [c for c in X.columns if c not in META]
    sens = [c for c in Y.columns if c not in META]
    s8 = {
        n: pd.read_excel(f"{data}/8.xlsx", sheet_name=n)
        for n in ["Sensory thresholds", "Sensory names", "Beer Prices", "Calibrated chemical dataset"]
    }
    bp = s8["Beer Prices"].copy()
    bp["beer"] = bp["beer"].astype(int)
    bp = bp.set_index("beer").reindex(X.beer.values)
    cat = s8["Sensory names"]
    cat = cat[cat.dataset == "Trained panel"].set_index("R_name").Category_Paper.reindex(sens)
    t40b = [s for s in sens if cat[s] in ("Aroma", "Taste") and s not in FAULTS]  # 附件8命名表: 香气+滋味, 去五项缺陷
    t40a = [s for s in sens if s not in FAULTS + ["metallic", "orange", "coriander", "clove", "overall"]]  # 评分卡常规37项+酸类3项
    out = dict(
        X=X,
        Y=Y,
        chem=chem,
        sens=sens,
        style=X.tasting_category_fine.values,
        abv=pd.to_numeric(bp.ABV, errors="coerce").values,
        coarse=bp.tasting_category.values,
        s8=s8,
        T40B=t40b,
        T40A=t40a,
        cat=cat,
        C2=pd.read_csv(f"{data}/2.csv", index_col=0),
        D7=pd.read_csv(f"{data}/7.csv").set_index("beer").reindex(X.beer.values),
    )
    # 字段元数据（来源、单位、是否定标、在附件2中的名称）：初赛阶段由附件 8 的化合物命名表整理，复赛沿用
    out["meta"] = pd.read_csv(f"{derived}/chemical_metadata.csv").set_index("field").reindex(chem)
    # 逐酒的评分卡（0–6）均分：由公开的逐人评审记录按酒平均得到（build_inputs.py），只用于卡面量纲的报告与缺陷事件的定义
    out["raw_mean"] = pd.read_csv(f"{derived}/raw_panel_means.csv").set_index("beer").reindex(X.beer.values)[sens]
    out["XL"], out["scale"], out["audit"] = unified_log(X, chem, s8["Calibrated chemical dataset"])
    return out


def unified_log(X, chem, cal_sheet, tol=1e-6):
    """把附件 1 整理到统一的 log10 尺度（问题一使用；问题二的模型只用秩，对单调变换不变，仍直接读附件 1）。
    附件 1 的尺度并不统一：与附件 8 定标表逐格比对，有定标值的字段中一部分是定标值的 log10，另一部分是定标值本身
    （原研究只对服从对数正态的指标取了对数）；没有定标值的半定量字段是丰度的 log10。处理规则：
      1) 未取对数的定标字段取 log10；这些字段里定标值为 0 的单元格在附件 1 中是空值，按数据方对已取对数字段的惯例置为该字段最小正值的一半；
         这些字段还含少量比中位数低 3 个数量级以上的近零值（积分噪声），而数据方已取对数的字段里下限值从不低于中位数 3 个数量级，
         因此下限取 max(最小正值的一半, 中位数的千分之一)，低于下限的值与零值一并置为下限；
      2) 已取对数的定标字段里，定标表为空（未检测）却被填成下限值的单元格恢复为缺失，不当作“测得且很低”；
      3) 其余单元格不动（定标值为 0 或为负的单元格沿用数据方的下限值；附件 1 与定标表不一致的少量单元格以附件 1 为准）。
    返回 (统一尺度的数据框, 各字段的尺度标记, 逐格比对的计数)。"""
    cal = cal_sheet.copy()
    cal["beer"] = cal["beer"].astype(int)
    cal = cal.set_index("beer").reindex(X.beer.values)
    XL = X.copy()
    scale = {}
    cnt = dict(log_match=0, log_zero_to_floor=0, log_unmeasured_to_floor=0, log_negative_to_floor=0, log_other=0, log_max_floor_depth=0.0,
               raw_match=0, raw_zero_to_nan=0, raw_unmeasured_to_value=0, raw_other=0, raw_censored=0, raw_cols_censored=0)
    for c in chem:
        x = X[c].values.astype(float)
        if c not in cal.columns:
            scale[c] = "abundance_log10"
            continue
        v = pd.to_numeric(cal[c], errors="coerce").values.astype(float)
        pos = np.isfinite(v) & (v > 0) & np.isfinite(x)
        lv = np.log10(np.where(pos, v, 1.0))
        is_log = pos & (np.abs(x - lv) <= tol * np.maximum(1.0, np.abs(lv)))
        is_raw = pos & (np.abs(x - v) <= tol * np.maximum(1.0, np.abs(v)))
        if is_log.sum() >= is_raw.sum():
            scale[c] = "log10"
            floor = np.log10(0.5 * v[np.isfinite(v) & (v > 0)].min())
            at_floor = np.isfinite(x) & (np.abs(x - floor) <= tol)
            unmeasured = np.isnan(v) & at_floor
            cnt["log_match"] += int(is_log.sum())
            cnt["log_zero_to_floor"] += int(((v == 0) & at_floor).sum())
            cnt["log_unmeasured_to_floor"] += int(unmeasured.sum())
            cnt["log_negative_to_floor"] += int(((v < 0) & at_floor).sum())
            cnt["log_other"] += int(len(x) - is_log.sum() - (((v == 0) | (v < 0) | np.isnan(v)) & at_floor).sum() - (np.isnan(x) & np.isnan(v)).sum())
            cnt["log_max_floor_depth"] = max(cnt["log_max_floor_depth"], float(np.median(x[np.isfinite(x)]) - floor))
            y = x.copy()
            y[unmeasured] = np.nan
        else:
            scale[c] = "raw_to_log10"
            ok = np.isfinite(x) & (x > 0)
            lx = np.log10(x[ok])
            floor = max(np.log10(0.5 * x[ok].min()), float(np.median(lx)) - 3.0)
            y = np.full(len(x), np.nan)
            y[ok] = np.maximum(lx, floor)
            zero = np.isnan(x) & (v == 0)
            y[zero] = floor
            cnt["raw_censored"] += int((lx < floor).sum())
            cnt["raw_cols_censored"] += int((lx < floor).any())
            cnt["raw_match"] += int(is_raw.sum())
            cnt["raw_zero_to_nan"] += int(zero.sum())
            cnt["raw_unmeasured_to_value"] += int((np.isnan(v) & np.isfinite(x)).sum())
            cnt["raw_other"] += int((np.isfinite(v) & (v > 0) & np.isfinite(x) & ~is_raw).sum())
        XL[c] = y
    sc = pd.Series(scale).reindex(chem)
    cnt.update(
        n_log10=int((sc == "log10").sum()),
        n_raw=int((sc == "raw_to_log10").sum()),
        n_abundance=int((sc == "abundance_log10").sum()),
        n_nan_file=int(X[chem].isna().sum().sum()),
        n_nan_unified=int(XL[chem].isna().sum().sum()),
        n_cells=int(len(X) * len(chem)),
    )
    return XL, sc, cnt


def load_q1(scale="log", **kw):
    """问题一的数据入口：scale="log" 时化合物矩阵换成统一 log10 尺度（unified_log）；scale="native" 时保留附件 1 的原始尺度（稳健性对照）。"""
    D = load(**kw)
    D["X_file"] = D["X"]
    if scale == "log":
        D["X"] = D["XL"]
    elif scale != "native":
        raise ValueError(scale)
    return D


def copula_corr(C2, names, gamma=0.10):
    """Spearman -> 高斯Copula潜相关 (2 sin(pi rho/6))，并向单位阵收缩以保证正定。"""
    Rs = C2.loc[names, names].values.astype(float)
    Rs = (Rs + Rs.T) / 2
    np.fill_diagonal(Rs, 1.0)
    return (1 - gamma) * 2 * np.sin(np.pi * Rs / 6) + gamma * np.eye(len(names))


class CopulaImputer:
    """训练集经验边际 + 给定潜相关阵的条件均值/条件抽样填补。"""

    def __init__(self, Rp):
        self.Rp = Rp

    def fit(self, A):
        self.mg = [np.sort(A[~np.isnan(A[:, j]), j]) for j in range(A.shape[1])]
        return self

    def _z(self, A):
        Z = np.full(A.shape, np.nan)
        for j, v in enumerate(self.mg):
            ok = ~np.isnan(A[:, j])
            x = A[ok, j]
            r = (np.searchsorted(v, x, "left") + np.searchsorted(v, x, "right")) / 2
            Z[ok, j] = norm.ppf(np.clip(r / len(v), 0.5 / len(v), 1 - 0.5 / len(v)))
        return Z

    def transform(self, A, draws=0, rng=None):
        Z = self._z(A)
        outs = [A.copy() for _ in range(max(draws, 1))]
        for i in range(A.shape[0]):
            m = np.isnan(A[i])
            o = ~m
            if not m.any():
                continue
            if o.any():
                K = np.linalg.solve(self.Rp[np.ix_(o, o)], self.Rp[np.ix_(o, m)]).T
                mu = K @ Z[i, o]
                S = self.Rp[np.ix_(m, m)] - K @ self.Rp[np.ix_(o, m)]
            else:
                mu = np.zeros(m.sum())
                S = self.Rp[np.ix_(m, m)]
            idx = np.where(m)[0]
            for d, out in enumerate(outs):
                z = mu if draws == 0 else rng.multivariate_normal(mu, (S + S.T) / 2, method="eigh")
                out[i, idx] = [np.quantile(self.mg[j], norm.cdf(v)) for j, v in zip(idx, z)]
        return outs[0] if draws == 0 else outs


def mcar(A, rate, rng):
    out = A.copy()
    out[rng.random(A.shape) < rate] = np.nan
    return out


# ---------- 化合物功能组（问题一的调控单元；按字段名规则划分，每个字段只属于一组） ----------
def groups(chem, meta):
    org = meta.origin_paper.fillna("NA").to_dict()
    g = {}

    def put(name, cond):
        for c in chem:
            if c not in g and cond(c):
                g[c] = name

    put("内标", lambda c: org.get(c) == "Internal standard solution")
    put("乙醇与热量", lambda c: c in ("ethanol..v.v.", "kcalperc"))
    put("甘油", lambda c: c == "glycerol")
    put("CO2", lambda c: c == "CO2.PSI.")
    put("苦味物质", lambda c: c == "bitterness")
    put("糖与浸出物", lambda c: c in ("GFS", "unfermentables"))
    put("酸与pH", lambda c: c in ("pH", "acetic_acid.g.L.", "lactic_acid.mg.L.", "acids_sum", "ethyl.lactate", "isoamyl.lactate"))
    put("硫化物", lambda c: c in ("DMS", "CS2", "DES", "H2S", "MeSH", "SO2.mg.L.", "X3.methylthio.propanol", "sulfur_sum"))
    put("麦芽基质", lambda c: c in ("color.EBC.", "protein.g.L.", "betaglucan.mg.L.", "ammonia.mg.L.", "iron"))
    put("热负荷标志物", lambda c: bool(re.search(r"furan|furfural|pyrazine|isomaltol|furoate|acetylpyrrole", c)))
    put(
        "羰基与老化物",
        lambda c: bool(
            re.search(r"^acetaldehyde|butanedione|methylbutanal|nonanal|nonenal|decadienal|benzaldehyde|^phenylacetaldehyde|hepten.2.one", c)
        ),
    )
    put("酚类", lambda c: bool(re.search(r"X4VG|ethyl.phenol|ethyl.guaiacol|eugenol|cresol|vanillin|styrene", c)))
    put("乙酸酯", lambda c: org.get(c) == "Yeast" and bool(re.search(r"(?<!phenyl)acetate$", c)))
    put(
        "高级醇",
        lambda c: org.get(c) == "Yeast"
        and bool(re.search(r"alcohol|anol$|propanol|butanol|pentanol|hexanol|heptanol|octanol|nonanol|decanol|octen.3.ol", c)),
    )
    put(
        "乙酯及其他酯",
        lambda c: (
            org.get(c) == "Yeast" or c in ("ethyl_2.methyl_butyrate", "ethyl_isovalerate", "esters_sum", "ethyl.nicotinate", "ethyl..E..cinnamate")
        ),
    )
    put("酒花香气物", lambda c: org.get(c) == "Hops" or c == "aroma_hops_sum")
    put("香料物", lambda c: org.get(c) == "Spices")
    put("其他", lambda c: True)
    return pd.Series(g).reindex(chem)


# 匹配用"原料特征"：酒花、香料来源的化合物加麦芽基质指标；不含发酵产物、糖、酸、硫化物与热负荷标志物
def signature_mask(chem, meta, grp):
    return np.array([(grp[c] in ("酒花香气物", "香料物", "麦芽基质", "苦味物质")) for c in chem])
