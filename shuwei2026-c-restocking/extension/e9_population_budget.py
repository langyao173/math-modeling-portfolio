"""Control expected pilot spending for every composition of a 300-seed pool."""
import numpy as np
import pandas as pd

from e8_stopping_budget import OUT, NAMES, LABELS, PAIRS, PLANS, TOL, solve, boundary


def composition_costs(n):
    # The first two winner labels are an unordered sample without replacement.
    counts = np.array([(a, b, n-a-b) for a in range(n+1) for b in range(n+1-a)])
    mass = np.stack([counts[:, i]*(counts[:, i]-1) if i == j else 2*counts[:, i]*counts[:, j]
                     for i, j in PAIRS], axis=1)
    assert (mass.sum(1) == n*(n-1)).all()
    cost = 18 + 9*(mass @ PLANS.T)/(n*(n-1))
    return counts, np.column_stack((np.zeros((len(cost), len(NAMES))), cost))


def robust(r, costs, budget):
    # Start with the three pure compositions and a balanced one.
    active = list(np.flatnonzero(costs[:, LABELS.index("100101")] == 27))
    active.append(int(costs[:, LABELS.index("011010")].argmax()))
    while True:
        row = solve(r, costs[active], budget)
        used = costs @ row["x"]
        worst = int(used.argmax())
        if used[worst] <= budget+TOL:
            row.update(max_calls=used[worst], worst=worst, checked=len(active), active=active)
            del row["mean_calls"]
            return row
        assert worst not in active
        active.append(worst)


def main():
    frame = pd.read_csv(OUT/"e8_plans.csv", dtype={"plan": str})
    axes = ["split", "alpha", "beta"]
    columns = frame.pivot(index=axes, columns="plan", values=["regret", "calls"])
    r, c = (columns[k][LABELS].to_numpy() for k in ("regret", "calls"))
    info = columns.index.to_frame(index=False)
    counts, costs = composition_costs(300)
    assert len(costs) == 45451
    points = boundary(r, costs, robust)
    front, policies, dual = [], [], []
    for record in points:
        budget = record["budget"]
        x, w, v, active = (record.pop(k) for k in ("x", "w", "v", "active"))
        record["mean_calls"] = (c@x).mean()
        record["worst"] = "/".join(map(str, counts[record["worst"]]))
        front.append(record)
        policies.extend(dict(budget=budget, plan=LABELS[i], probability=x[i]) for i in np.flatnonzero(x))
        for i in np.flatnonzero(w):
            dual.append(dict(budget=budget, term="regret", index=int(i), weight=w[i], **info.iloc[i].to_dict()))
        for i in np.flatnonzero(v):
            dual.append(dict(budget=budget, term="calls", index=active[i], weight=v[i],
                             **dict(zip(NAMES[:3], counts[active[i]]))))
    rows, transfer = [], []
    for b in (0, 6, 12, 18, 21, 24, 27):
        design, empirical = robust(r, costs, b), solve(r, c, b)
        rows.append(dict(budget=b, empirical_regret=empirical["regret"],
                         empirical_max_calls=max(costs@empirical["x"]), robust_regret=design["regret"],
                         robust_max_calls=design["max_calls"], mean_calls=(c@design["x"]).mean()))
        for ids in info.groupby(["alpha", "beta"]).indices.values():
            mask = ~info.index.isin(ids)
            x = robust(r[mask], costs, b)["x"]
            transfer.append(info.iloc[ids].assign(budget=b, regret=r[ids]@x, calls=c[ids]@x))
    # Under an individual cap, even a rare third round must fit.
    hard = []
    for b, k in [(0, len(NAMES)), (18, len(NAMES)+1), (27, len(LABELS))]:
        decision = solve(r[:, :k], c[:, :k], b)
        hard.extend(dict(budget=b, regret=decision["regret"], plan=LABELS[i], probability=decision["x"][i])
                    for i in np.flatnonzero(decision["x"]))
    table = pd.DataFrame(rows)
    output = dict(frontier=pd.DataFrame(front), choices=pd.DataFrame(policies), dual=pd.DataFrame(dual),
                  scores=table, transfer=pd.concat(transfer), hard=pd.DataFrame(hard))
    for label, result in output.items():
        result.to_csv(OUT/f"e9_{label}.csv", index=False, float_format="%.16g", lineterminator="\n")
    print(len(points), "supports")
    print(table.to_string(index=False))
    print(output["transfer"].groupby("budget")[["regret", "calls"]].max().to_string())


if __name__ == "__main__":
    main()
