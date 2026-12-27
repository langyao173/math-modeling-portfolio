"""Choose recipients and messages jointly, with an exact quota for each message."""
from hashlib import sha256
from heapq import heappush, heapreplace
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/extension"
SHA = "0e5893329d8b93cefecc571777672028290ab69865718020c78c7284f291aece"


def top_sum(scores, k):
    """Value of the best k slots in each prefix, including the empty prefix."""
    out = np.full(len(scores)+1,-np.inf)
    heap, total = [], 0.
    for j,y in enumerate(scores,1):
        if j <= k:
            heappush(heap,y)
            total += y
        elif y > heap[0]:
            total += y-heapreplace(heap,y)
        if j >= k:
            out[j] = total
    return out


def best(scores, k):
    return np.argsort(-scores,kind="stable")[:k]


def assign(a,b,m,n):
    """Exact two-message allocation. Zero denotes no contact."""
    if m < 0 or n < 0 or m+n > len(a):
        raise ValueError("The two quotas must fit in the pool.")
    out = np.zeros(len(a),dtype=int)
    if not m or not n:
        if m:
            out[best(a,m)] = 1
        if n:
            out[best(b,n)] = 2
        return out
    order = np.argsort(b-a,kind="stable")
    left = top_sum(a[order],m)
    right = top_sum(b[order[::-1]],n)[::-1]
    r = np.argmax(left+right)
    out[order[:r][best(a[order[:r]],m)]] = 1
    out[order[r:][best(b[order[r:]],n)]] = 2
    np.testing.assert_allclose(a[out==1].sum()+b[out==2].sum(),left[r]+right[r],atol=1e-8)
    return out


def designs(mu, total):
    m = total//2
    a,b = mu[:,1]-mu[:,0],mu[:,2]-mu[:,0]
    pooled = best((a+b)/2,total)
    response = best(mu[:,1]+mu[:,2],total)
    # Fractional rows are exact expectations under uniform random quotas.
    random = np.full((len(mu),2),m/len(mu))
    yield "random", random
    for name, chosen in [("response",response),("pooled",pooled)]:
        x = np.zeros_like(random)
        x[chosen] = .5
        yield name, x
    sorted_pool = pooled[np.argsort((b-a)[pooled],kind="stable")]
    split = np.zeros_like(random)
    split[sorted_pool[:m],0] = 1
    split[sorted_pool[m:],1] = 1
    yield "match_only", split
    for share in (0,25,50,75,100):
        size = total*share//100
        chosen = assign(a,b,size,total-size)
        yield f"joint_{share}", np.column_stack((chosen==1,chosen==2)).astype(float)
    direct = assign(mu[:,1],mu[:,2],m,m)
    yield "response_joint", np.column_stack((direct==1,direct==2)).astype(float)
    contact = best(np.maximum(a,b),total)
    flexible = np.zeros_like(random)
    flexible[contact,(b[contact]>a[contact]).astype(int)] = 1
    yield "unrestricted", flexible


def score(mu,t,y,total):
    observed = np.eye(3)[t]
    ipw = 3*observed*y[:,None]
    dr = mu+3*observed*(y[:,None]-mu)
    differences = [values[:,1:]-values[:,[0]] for values in (mu,ipw,dr)]
    chosen = np.zeros(len(mu))
    for name, plan in designs(mu,total):
        if name == "pooled":
            chosen = plan.sum(1)
        assert np.all(plan.sum(1)<=1) and np.isclose(plan.sum(),total)
        if name not in ("unrestricted","joint_0","joint_25","joint_75","joint_100"):
            np.testing.assert_allclose(plan.sum(0),total/2)
        estimates = [(plan*d).sum()*1000/len(mu) for d in differences]
        yield dict(rule=name,capacity=total/len(mu),persons=len(mu),contact=total,
                   share_A=plan[:,0].sum()/total,model=estimates[0],ipw=estimates[1],dr=estimates[2],
                   turnover=np.nan if name in ("random","response") else 1.-chosen@plan.sum(1)/total)


def fitted(source):
    if sha256(source.read_bytes()).hexdigest() != SHA:
        raise ValueError("Expected the original Hillstrom CSV (see project README).")
    data = pd.read_csv(source)
    x = pd.get_dummies(data[["recency","history","mens","womens","newbie","zip_code","channel"]],
                       columns=["zip_code","channel"],dtype=float).to_numpy()
    t = data.segment.map({"No E-Mail":0,"Mens E-Mail":1,"Womens E-Mail":2}).to_numpy()
    y = data.visit.to_numpy()
    for repeat in range(5):
        folds = KFold(5,shuffle=True,random_state=20261227+repeat)
        for fold,(tr,te) in enumerate(folds.split(x)):
            scaled = StandardScaler().fit(x[tr]).transform(x)
            for model in ("logit","boosting"):
                forecasts = []
                for j in range(3):
                    ids = tr[t[tr]==j]
                    if model == "logit":
                        estimator = LogisticRegression(C=1.,max_iter=500)
                    else:
                        estimator = HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=7,
                            learning_rate=.05,min_samples_leaf=200,l2_regularization=1.,early_stopping=False,
                            random_state=0)
                    fit = estimator.fit(scaled[ids],y[ids])
                    forecasts.append(fit.predict_proba(scaled[te])[:,1])
                mu = np.column_stack(forecasts)
                yield repeat, fold, model, mu, t[te], y[te]


def run(source):
    rows = []
    for repeat, fold, model, mu, t, y in fitted(source):
        for fraction in [.10,.30,.50]:
            scores = list(score(mu,t,y,round(fraction*len(y))))
            pred = {r["rule"]:r["model"] for r in scores}
            assert pred["unrestricted"]+1e-8 >= max(pred.values())
            assert pred["joint_50"]+1e-8 >= pred["match_only"] >= pred["pooled"]-1e-8
            rows.extend(dict(repeat=repeat,fold=fold,learner=model,**row) for row in scores)
        if fold == 4 and model == 'boosting':
            print('repeat',repeat,flush=True)
    by_fold = pd.DataFrame(rows)
    by_repeat = by_fold.groupby(["learner","capacity","rule","repeat"],as_index=False)[
        ["share_A","model","ipw","dr","turnover"]].mean()
    summary = by_repeat.groupby(["learner","capacity","rule"],as_index=False).agg(
        estimated=("dr","mean"),minimum=("dr","min"),maximum=("dr","max"),ipw=("ipw","mean"),
        predicted=("model","mean"),turnover=("turnover","mean"),share_A=("share_A","mean"))
    for name, frame in [("folds",by_fold),("repeats",by_repeat),("summary",summary)]:
        frame.to_csv(OUT / f"e5_{name}.csv",index=False,float_format="%.12g",lineterminator="\n")
    print(summary.query("capacity==.3").round(3).to_string(index=False))


if __name__ == "__main__":
    run(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT / "data/hillstrom.csv")
