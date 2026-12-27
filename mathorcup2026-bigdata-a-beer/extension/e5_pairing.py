"""Fair two-beer panels with equal inclusion probabilities and selectable partners."""
import argparse

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import linear_sum_assignment, linprog
from scipy.spatial.distance import cdist
from scipy.stats import rankdata
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold

from e4_new_style import ROOT, OUT, chemistry

HERE = OUT/"pairing"
PREDICTIONS = HERE/"predictions.npz"
RIDGES = (.01, .1, 1., 10., 1000.)


def observations():
    book = ROOT/"data/external/schreurs2024_supplementary.xlsx"
    df = pd.read_excel(book, sheet_name="Supplementary File S1").set_index("beer")
    panel = pd.read_excel(book, sheet_name="Supplementary File S4").set_index("beer").loc[df.index]
    x = df.loc[:, "acetaldehyde":"sulfur_sum"].to_numpy(float)
    target = panel.loc[:, "A_malt_all":"overall"]
    labels, groups = np.unique(df.tasting_category_fine, return_inverse=True)
    return x, target.to_numpy(float), target.columns, labels, groups


def forecasts(x, y, groups):
    # Each outer slice excludes one entire style. For training partners,
    # predict each of the other styles from the remaining four inner folds.
    z = np.empty((len(np.unique(groups)), *y.shape))
    for i, fold in enumerate(z):
        tr, te = np.flatnonzero(groups != i), np.flatnonzero(groups == i)
        fold[te] = chemistry(x, y, tr, te)
        for a, b in GroupKFold(5).split(x[tr], groups=groups[tr]):
            fold[tr[b]] = chemistry(x, y, tr[a], tr[b])
        print("Style", i, flush=True)
    return z


def distance(v):
    return cdist(v, v, "sqeuclidean")/v.shape[1]


def contrast(r, weight):
    n = len(r)
    return distance(r*np.sqrt(weight/(n-2)+weight**2/4))


def loss_matrix(r, weight):
    """All unordered pairs. Average over the n-2 untouched beers and 50 attributes."""
    n = len(r)
    sq = np.mean(r**2, axis=1)
    base = (sq.sum()-sq[None, :]-sq[:, None])/(n-2)
    total = r[None, :, :]+r[:, None, :]
    errors = base - np.mean(weight*total*(r.sum(0)-total), axis=2)/(n-2)
    return errors+np.mean((weight*total)**2, axis=2)/4


def residualise(d):
    """Project off the terms u_i + u_j on the off-diagonal of a symmetric array."""
    n = len(d)
    s = d.sum(axis=1)
    u = (s-s.sum(0)/(2*(n-1)))/(n-2)
    z = d-u[:, None]-u[None, :]
    z[np.arange(n), np.arange(n)] = 0
    return z


def fit_scores(features, residuals, groups, hold, weight, power, project=True):
    # The response is never constructed from the held-out labels.
    X, Y = [], []
    for g in np.unique(groups):
        idx = groups == g
        n = idx.sum()
        u = features[idx]
        d = abs(u[:, None, :]-u[None, :, :])**power
        if g == hold:
            test = d
            continue
        v = contrast(residuals[idx], weight)
        if project:
            d, v = residualise(d), residualise(v)
        a, b = np.triu_indices(n, 1)
        X.append(d[a, b]/np.sqrt(n))
        Y.append(v[a, b]/np.sqrt(n))
    X, Y = np.vstack(X), np.concatenate(Y)
    gram = X.T@X
    rhs = X.T@Y
    scale = np.trace(gram)/len(gram)
    for penalty in RIDGES:
        coefs = np.linalg.solve(gram+penalty*scale*np.eye(len(gram)), rhs)
        yield penalty, test@coefs


def ensemble(values):
    # For three beers every fair plan has the same unordered pair probabilities.
    result = []
    for d in values:
        z = residualise(d)
        scale = np.mean(z*z)**.5
        result.append(z/scale if len(d) > 3 and scale > 1e-12 else np.zeros_like(z))
    return np.mean(result, axis=0)


def scores(x, prediction, residuals, groups, i, w):
    te = groups == i
    x = SimpleImputer(strategy="median").fit(x[~te]).transform(x)
    raw = StandardScaler().fit(x[~te]).transform(x)
    ranks = rankdata(x, axis=0)/len(x)
    blocks = dict(ranks=ranks, raw=raw, forecast=prediction,
                  joint=np.column_stack((ranks, prediction)))
    models, control = {}, []
    for label, data in blocks.items():
        for power in (1, 2):
            for penalty, m in fit_scores(data, residuals, groups, i, w, power):
                models[f"{label}_p{power}_ridge{penalty:g}"] = m
        control.extend(m for _, m in fit_scores(data, residuals, groups, i, w, 2, False))
    projected = ensemble(m for k, m in models.items() if "_p2_" in k)
    return dict(chemical=distance(raw[te]), rank_l1=cdist(ranks[te], ranks[te], "cityblock"),
                forecast=contrast(prediction[te], w), unprojected=ensemble(control),
                projected=projected, reverse=-projected, both_powers=ensemble(models.values()),
                **models)


def pairing(score, degree):
    """Maximise a symmetric score over loop-free directed regular assignments."""
    n = len(score)
    allowed = ~np.eye(n, dtype=bool)
    if degree == n-1:
        return allowed/(n-1)
    if degree == 1:
        a, b = linear_sum_assignment(np.where(allowed, score, -np.inf), maximize=True)
        edges = np.zeros((n, n))
        edges[a, b] = 1
    else:
        # Bipartite incidence is totally unimodular. Each cell has capacity one.
        row, col = np.nonzero(allowed)
        e = np.arange(len(row))
        matrix = sparse.csr_matrix((np.ones(2*len(e)), (np.r_[row, col+n], np.r_[e, e])),
                                   shape=(2*n, len(e)))
        result = linprog(-score[allowed], A_eq=matrix, b_eq=np.full(2*n, degree),
                         bounds=(0, 1), method="highs-ds")
        if not result.success:
            raise RuntimeError(result.message)
        np.testing.assert_allclose(result.x, result.x.round(), atol=1e-8)
        edges = np.zeros((n, n))
        edges[allowed] = result.x.round()
    assert not np.trace(edges) and np.all(edges.sum(0) == degree) and np.all(edges.sum(1) == degree)
    return edges/degree


def write(frame, stem):
    frame.to_csv(HERE/(stem+".csv"), index=False, float_format="%.12g", lineterminator="\n")


def main(refit):
    HERE.mkdir(exist_ok=True)
    x, y, attrs, labels, groups = observations()
    if refit:
        z = forecasts(x, y, groups)
        np.savez_compressed(PREDICTIONS, values=np.rint(1e7*z).astype(np.int64))
    z = np.load(PREDICTIONS)["values"]/1e7
    coeff = pd.read_csv(OUT/"e4_coefficients.csv").query("k==2")
    weights = coeff.pivot(index="style", columns="attribute", values="weight").loc[:, attrs]
    records, tables, degree_rows = [], [], []
    for i, label in enumerate(labels):
        te = groups == i
        n = te.sum()
        ids = np.flatnonzero(te)
        s = y[~te].std(0)
        w = weights.loc[i].to_numpy()
        residuals = (y-z[i])/s
        rules = scores(x, z[i]/s, residuals, groups, i, w)
        r = residuals[te]
        oracle = contrast(r, w)
        risk = loss_matrix(r, w)
        uniform = pairing(oracle, n-1)
        reference = (uniform*risk).sum()/n
        # Independent check of both the direct error formula and the distance identity.
        for j, k in zip(*np.triu_indices(n, 1)):
            keep = (ids != ids[j]) & (ids != ids[k])
            observed = ((r[keep]-w*(r[j]+r[k])/2)**2).mean()
            assert abs(observed-risk[j, k]) < 1e-11
        metadata = dict(style=i, name=label, n=n)
        rules.update(oracle=oracle, worst=-oracle, uniform=np.zeros_like(oracle))
        for name, score in rules.items():
            plan = pairing(score, n-1 if name == "uniform" else 1)
            value = (risk*plan).sum()/n
            assert abs(reference-value-((plan-uniform)*oracle).sum()/n) < 1e-11
            records.append(dict(**metadata, rule=name, loss=value, gain=reference-value,
                                base=np.mean(r*r)))
        for d in range(1, n):
            plan = pairing(rules["projected"], d)
            bound = pairing(oracle, d)
            actual = (plan*risk).sum()/n
            degree_rows.append(dict(**metadata, partners=d, loss=actual, gain=reference-actual,
                                    hindsight=(bound*risk).sum()/n,
                                    objective=(plan*rules["projected"]).sum()/n))
            if d == 1:
                for j, k in zip(*np.triu_indices(n, 1)):
                    tables.append(dict(**metadata, first_row=ids[j], second_row=ids[k],
                                       loss=risk[j, k], contrast=oracle[j, k],
                                       score=rules["projected"][j, k], forward=int(plan[j, k]),
                                       backward=int(plan[k, j])))
    styles = pd.DataFrame(records)
    summary = styles.assign(wins=styles.gain > 1e-10, ties=abs(styles.gain) <= 1e-10,
                            weighted=styles.n*styles.loss/len(groups)).groupby("rule").agg(
        equal_beers=("weighted", "sum"), equal_styles=("loss", "mean"),
        wins=("wins", "sum"), ties=("ties", "sum")).reset_index()
    degree = pd.DataFrame(degree_rows)
    budgets = []
    for pct in [0, 10, 20, 25, 33, 50, 67, 75, 90, 100]:
        active = degree[degree.partners == np.maximum(1, np.ceil((degree.n-1)*pct/100))]
        assert len(active) == len(labels)
        budgets.append(dict(percent=pct, min_partners=active.partners.min(),
                            total_partners=(active.partners*active.n).sum(),
                            loss=active.loss@active.n/len(groups),
                            hindsight=active.hindsight@active.n/len(groups)))
    for table, stem in [(summary, "summary"), (styles, "styles"), (pd.DataFrame(tables), "pairs"),
                        (degree, "partners"), (pd.DataFrame(budgets), "flexibility")]:
        write(table, stem)
    print(summary[~summary.rule.str.contains("_ridge")].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refit", action="store_true", help="Refit all 132 chemistry models")
    main(parser.parse_args().refit)
