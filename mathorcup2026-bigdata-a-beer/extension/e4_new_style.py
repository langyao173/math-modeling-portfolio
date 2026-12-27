"""How many panel ratings help when the beer style is new to the chemistry model?"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/extension"


def chemistry(x, y, train, test):
    impute = SimpleImputer(strategy="median").fit(x[train])
    scale = StandardScaler().fit(y[train])
    model = ExtraTreesRegressor(n_estimators=500, min_samples_leaf=2, max_features=.3,
                                random_state=0, n_jobs=2)
    model.fit(impute.transform(x[train]), scale.transform(y[train]))
    return scale.inverse_transform(model.predict(impute.transform(x[test])))


def moments(z):
    """Each target shares its style with n other beers. Exclude the target from both moments."""
    n = len(z)-1
    mu = (z.sum(axis=0)-z)/n
    variance = np.maximum(0., ((z*z).sum(axis=0)-z*z)/n - mu*mu)
    return mu, variance


def weights(x, y, groups, m):
    # Cross-fit on whole training styles. Each training target gets the same weight.
    residual = np.empty_like(y)
    for tr, va in GroupKFold(5).split(x, groups=groups):
        residual[va] = y[va]-chemistry(x, y, tr, va)
    result = {}
    for k in m:
        numerator, denominator = np.zeros(y.shape[1]), np.zeros(y.shape[1])
        for group in np.unique(groups):
            z = residual[groups == group]
            n = len(z)-1
            if n < k:
                continue
            mu, var = moments(z)
            numerator += (z*mu).sum(axis=0)
            denominator += (mu*mu + var*(n-k)/(k*(n-1))).sum(axis=0)
        result[k] = np.clip(numerator/denominator, 0., 1.)
    return result


def expected_errors(y, forecast, k, weight):
    """Exact squared errors averaged over all subsets of k other beers in this style."""
    n = len(y)-1
    residual = y-forecast
    mu, var = moments(residual)
    return (residual-weight*mu)**2 + weight**2*var*(n-k)/(k*(n-1))


def main():
    book = ROOT / "data/external/schreurs2024_supplementary.xlsx"
    df = pd.read_excel(book, sheet_name="Supplementary File S1").set_index("beer")
    panel = pd.read_excel(book, sheet_name="Supplementary File S4").set_index("beer").loc[df.index]
    target = panel.loc[:, "A_malt_all":"overall"]
    x = df.loc[:, "acetaldehyde":"sulfur_sum"].to_numpy(float)
    y = target.to_numpy(float)
    labels, groups = np.unique(df.tasting_category_fine, return_inverse=True)
    assert x.shape == (250,231) and y.shape == (250,50) and len(labels) == 22
    raw, details, coefficients = [], [], []
    for group in range(len(labels)):
        tr, te = np.flatnonzero(groups != group), np.flatnonzero(groups == group)
        ks = [m for m in (1,2,4) if len(te) > m]
        fit = weights(x[tr],y[tr],groups[tr],ks)
        forecast = chemistry(x,y,tr,te)
        scale = y[tr].var(axis=0)
        assert (scale>0).all()
        for m in ks:
            methods = {"chemistry":(forecast,0.),"tasting_only":(np.zeros_like(forecast),1.),
                       "full_offset":(forecast,1.), "fixed_shrinkage":(forecast,m/(1+m)),
                       "learned_shrinkage":(forecast,fit[m])}
            for j,name in enumerate(target.columns):
                coefficients.append(dict(style=group, k=m, attribute=name, weight=fit[m][j]))
            for name,(pred,alpha) in methods.items():
                errors = expected_errors(y[te],pred,m,alpha)/scale
                raw.append(dict(style=group,k=m,rule=name,beers=len(te),loss=errors.mean()))
                details.append(dict(k=m,rule=name,beers=len(te),**dict(zip(target.columns,errors.sum(axis=0)))))
        print("style",group,"targets",len(te),flush=True)
    records = pd.DataFrame(raw)
    means = records.assign(total=records.loss*records.beers).groupby(["k","rule"]).agg(
        beers=("beers","sum"), styles=("style","size"), equal_styles=("loss","mean"), total=("total","sum"))
    means["equal_beers"] = means.pop("total")/means.beers
    attributes = pd.DataFrame(details).groupby(["k","rule"]).sum()
    attributes = attributes.div(attributes.pop("beers"),axis=0)
    for n, tab in [("styles",records),("coefficients",pd.DataFrame(coefficients)),
                   ("attributes",attributes.reset_index()),("summary",means.reset_index())]:
        tab.to_csv(OUT / f"e4_{n}.csv", index=False, float_format="%.13g", lineterminator="\n")
    print(means.round(5).to_string())


if __name__ == "__main__":
    main()
