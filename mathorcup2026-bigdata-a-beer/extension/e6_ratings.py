"""Buy individual ratings from a fixed number of beers under a common field budget."""
import numpy as np
import pandas as pd

from e4_new_style import ROOT, moments
from e5_pairing import HERE, PREDICTIONS, observations, write

CAPS = (2, 3, 4, 5, 6, 8, 10, 16)
BUDGETS = (0, 10, 20, 25, 40, 50, 75, 100)


def curves(groups, residuals, cap, common):
    # Expected MSE reduction per attribute for coefficient w is 2wa - w^2 b.
    a = np.zeros((cap+1, residuals.shape[1]))
    b = np.zeros_like(a)
    count = np.zeros((cap+1, 1))
    for g in np.unique(groups):
        r = residuals[groups == g]
        n = len(r)-1
        if common and n < cap:
            continue
        mu, v = moments(r)
        for k in range(1, min(n, cap)+1):
            a[k] += (r*mu).sum(0)
            b[k] += (mu**2 + v*(n-k)/(k*(n-1))).sum(0)
            count[k] += n+1
    count[0] = 1
    assert np.all(count > 0)
    return a/count, b/count


def allocations(values, budgets=BUDGETS):
    cap, size = values.shape
    # Spend exactly B scalar ratings. Each attribute is visited once.
    table = np.full((size+1, max(budgets)+1), -np.inf)
    table[0, 0] = 0
    use = np.zeros_like(table, dtype=int)
    for i in range(1, size+1):
        for k in range(cap):
            candidate = table[i-1, :table.shape[1]-k]+values[k, i-1]
            current = table[i, k:]
            improved = candidate > current
            current[improved] = candidate[improved]
            use[i, k:][improved] = k
    for budget in budgets:
        remaining = budget
        counts = np.empty(size, dtype=int)
        for i in reversed(range(size)):
            counts[i] = use[i+1, remaining]
            remaining -= counts[i]
        assert remaining == 0 and abs(values[counts, np.arange(size)].sum()-table[-1, budget]) < 1e-10
        yield budget, counts


def partial_pairs(i, r, te, pairs, w, expected, realised):
    """Use the same pair for every field. A single rating uses the first beer."""
    g = pairs[pairs["style"] == i]
    n = te.sum()
    edges = (g.forward+g.backward).to_numpy()
    d = (r[g.first_row]-r[g.second_row])**2
    factor = w/(n-2)
    factor[2] += w[2]**2/4
    bonus = factor*(np.average(d, weights=edges, axis=0)-d.mean(0))
    base = np.mean(r[te]**2)
    attr = np.arange(r.shape[1])
    # Directly average the errors over the n directed assignments. Each subject
    # has one possible second beer. Check all 101 budgets against the identity.
    raw = np.zeros_like(realised)
    for a, b, forward, backward in g[["first_row", "second_row", "forward", "backward"]].to_numpy():
        for j, k, take in ((a, b, forward), (b, a, backward)):
            if take:
                keep = te.copy()
                keep[[j, k]] = False
                offsets = np.array([np.zeros_like(w[0]), w[1]*r[j], w[2]*(r[j]+r[k])/2])
                raw += ((r[keep, None, :]-offsets)**2).mean(0)/n
    for budget, k in allocations(expected, range(101)):
        uniform = base-realised[k, attr].mean()
        paired = uniform-bonus[k, attr].mean()
        assert abs(raw[k, attr].mean()-paired) < 1e-10
        yield dict(style=i, n=n, budget=budget, uniform=uniform, projected=paired,
                   full=base-realised[2].mean(), singles=int((k == 1).sum()),
                   doubles=int((k == 2).sum()), counts="k"+"".join(map(str, k)))


def field_cards(joint, attrs, pairs):
    book = ROOT/"data/external/schreurs2024_supplementary.xlsx"
    ids = pd.read_excel(book, sheet_name="Supplementary File S1", usecols=["beer"]).beer.to_numpy()
    rows = []
    for edge in pairs.itertuples():
        a, b = ids[edge.first_row], ids[edge.second_row]
        for first, second, take in [(a, b, edge.forward), (b, a, edge.backward)]:
            if take:
                rows.append((edge.style, edge.name, first, second))
    dispatch = pd.DataFrame(rows, columns=["style", "name", "first_beer", "second_beer"])
    assert sorted(dispatch.first_beer) == sorted(dispatch.second_beer) == sorted(ids)
    counts = joint.query("budget==81").set_index("style").counts
    cards = pd.DataFrame([list(map(int, row[1:])) for row in counts], columns=attrs, index=counts.index)
    write(cards.T.rename_axis("attribute").reset_index(), "card_81")
    write(dispatch.sort_values(["style", "first_beer"]), "partners_81")


def main():
    _, y, attrs, labels, groups = observations()
    z = np.load(PREDICTIONS)["values"]/1e7
    styles, examples, joint = [], [], []
    pairs = pd.read_csv(HERE/'pairs.csv')
    j = np.arange(len(attrs))
    for i, label in enumerate(labels):
        te = groups == i
        n = te.sum()
        r = (y-z[i])/y[~te].std(0)
        base = (r[te]**2).mean()
        for limit in CAPS:
            cap = min(limit, n-1)
            A, B = curves(groups[te], r[te], cap, False)
            for common in (False, True):
                a, b = curves(groups[~te], r[~te], cap, common)
                alpha = np.clip(np.divide(a, b, out=np.zeros_like(a), where=b > 0), 0, 1)
                expected = alpha*(2*a-alpha*b)
                realised = alpha*(2*A-alpha*B)
                if limit == 2 and not common:
                    joint.extend(partial_pairs(i, r, te, pairs, alpha, expected, realised))
                for budget, k in allocations(expected):
                    gain = realised[k, j].mean()
                    # Allocate q ratings to every attribute, then one extra to a random subset.
                    q, rest = divmod(budget, len(attrs))
                    balanced = realised[q].mean()
                    if rest:
                        balanced += (realised[q+1]-realised[q]).mean()*rest/len(attrs)
                    styles.append(dict(style=i, name=label, n=n, cap=limit,
                                       support="common" if common else "eligible", budget=budget,
                                       active=(k > 0).sum(), available=cap, expected=expected[k, j].mean(),
                                       loss=base-gain, balanced=base-balanced,
                                       paired=base-realised[2].mean()*budget/100, base=base))
                    if not common and limit in (3, 5, 8) and budget in (25, 50, 100):
                        examples.extend(dict(style=i, cap=limit, budget=budget, attribute=t,
                                             ratings=k[m], coefficient=alpha[k[m], m],
                                             predicted_gain=expected[k[m], m], gain=realised[k[m], m])
                                        for m, t in enumerate(attrs))
    both = pd.DataFrame(joint)
    results = []
    for budget, g in both.groupby("budget"):
        weights = g.n/g.n.sum()
        diff = g.n*(g.full-g.projected)
        omit = (diff.sum()-diff)/(g.n.sum()-g.n)
        results.append(dict(budget=budget, uniform=g.uniform@weights, projected=g.projected@weights,
                            full=g.full@weights, worst_omission=omit.min(), best_omission=omit.max(),
                            style_wins=int((g.projected < g.full-1e-10).sum()),
                            equal_styles=g.projected.mean(), full_styles=g.full.mean()))
    write(pd.DataFrame(results), "joint")
    write(both, "joint_styles")
    field_cards(both, attrs, pairs)
    rows = pd.DataFrame(styles)
    fields = ["loss", "balanced", "paired", "base", "active"]
    index = ["cap", "support", "budget"]
    summary = rows.groupby(index).apply(
        lambda g: pd.Series({col: np.average(g[col], weights=g.n) for col in fields}
                            | {"mean_style": g.loss.mean(),
                               "style_wins": int((g.loss < g.balanced-1e-10).sum())}),
        include_groups=False).reset_index()
    write(rows, "ratings_styles")
    write(summary, "ratings")
    write(pd.DataFrame(examples), "ratings_allocations")
    print(summary.query("cap==3 and support=='eligible'").round(6).to_string(index=False))


if __name__ == "__main__":
    main()
