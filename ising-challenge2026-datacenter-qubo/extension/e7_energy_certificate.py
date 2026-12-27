"""Best constant price for the scenario-dominance proof. Standard library only."""
from collections import Counter, defaultdict
from csv import DictReader, DictWriter
from fractions import Fraction as F
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "results/extension"
WORST = "green_short_peak_price"
UNIT = 10**9


def rows(name):
    with (OUT / (name+".csv")).open(encoding="utf8",newline="") as f:
        return list(DictReader(f))


def read():
    hours = defaultdict(dict)
    for line in rows("e5_inputs"):
        t,name = int(line.pop("slot")),line.pop("scenario")
        hours[t][name] = {k:F(v) for k,v in line.items()}
    return [hours[t] for t in range(len(hours))]


def cost(row,z):
    energy = row["price"]*max(z-row["renewable"],0) + 5*max(row["renewable"]-z,0)
    short = max(row["target"]-max(row["reference"]-z,0),0)
    return energy + row["penalty"]*short


def gap(hour,rival,capped):
    w,r = hour[WORST],hour[rival]
    lo = w["low"]/UNIT
    hi = min(w["high"],w["peak"]) / UNIT if capped else w["high"]/UNIT
    knots = {lo,hi}
    for row in [w,r]:
        knots.update(z for z in [row["renewable"],row["reference"],row["reference"]-row["target"]]
                     if lo<z<hi)
    return [(z,cost(w,z)-cost(r,z)) for z in sorted(knots)]


def slope(x,y):
    return (y[1]-x[1])/(y[0]-x[0])


def lower_hull(points):
    hull = []
    for p in points:
        while len(hull)>1 and slope(*hull[-2:]) >= slope(hull[-1],p):
            hull.pop()
        hull.append(p)
    return hull


def price_bound(points,total):
    # Fill the lower convex envelopes in order of marginal cost. At the cut
    # the primal relaxation and the corresponding uniform-price bound coincide.
    remaining = total-sum(g[0][0] for g in points)
    value = sum(g[0][1] for g in points)
    assert remaining > 0
    segments = []
    for g in points:
        h = lower_hull(g)
        segments.extend((slope(a,b),b[0]-a[0]) for a,b in zip(h,h[1:]))
    for price,width in sorted(segments):
        used = min(remaining,width)
        value += used*price
        remaining -= used
        if not remaining:
            break
    assert not remaining
    dual = price*total+sum(min(y-price*z for z,y in g) for g in points)
    assert value==dual and dual>0
    return price,dual


def witness(case, hours, selections, counts, method):
    jobs = rows("e5_jobs")
    groups = rows("e5_groups")
    sizes = Counter(int(j["group"]) for j in jobs if j["alternative"])
    assert [sizes[i] for i in range(len(groups))]==[int(g["size"]) for g in groups]
    assert sum(int(j["delta_cost"]) for j in jobs) == 820584 <= 10**6
    solution = {r["job_id"]:r["action_id"] for r in selections}
    assert len(solution) == len(selections) == len(jobs)
    count = Counter()
    for j in jobs:
        action = solution[j["job"]]
        if action!=j["base"]:
            assert action==j["alternative"] and action
            count[int(j["group"])] += 1
    aggregate = {int(r["group"]):int(r["switched"]) for r in counts}
    assert len(aggregate) == len(counts) == len(groups)
    if method == "sweep":
        assert all(count[i] == aggregate[i] for i in range(len(groups)))
    objectives = []
    for representation, choices in [("jobs", count), ("groups", aggregate)]:
        load = [h[WORST]["anchor"] for h in hours]
        for i,r in enumerate(groups):
            assert int(r["group"])==i and 0<=choices[i]<=sizes[i]
            k = choices[i]*int(r["power_ticks"])
            load[int(r["origin"])] -= k
            load[int(r["destination"])] += k
        assert sum(load)==444424704
        if case=="capped":
            assert max(load)<=hours[0][WORST]["peak"]
        costs = {s:sum(cost(h[s],v/UNIT) for h,v in zip(hours,load)) for s in hours[0]}
        assert max(costs,key=costs.get)==WORST
        obj = sum(hours[0][s]["weight"]*c for s,c in costs.items())+max(costs.values())
        objectives.append(obj)
        print(case, method, representation, "objective", float(obj), "peak MW", float(max(load)/UNIT))
    return objectives


def analyse():
    hours = read()
    total = sum(h[WORST]["anchor"] for h in hours)/UNIT
    assert total==F(444424704,UNIT)
    weights = {k:r["weight"] for k,r in hours[0].items()}
    assert sum(weights.values())==1 and min(weights.values())>=F(1,20)
    assert all({k:r["weight"] for k,r in h.items()}==weights for h in hours)
    report = []
    for case in ["capped","free"]:
        for rival in sorted(set(hours[0])-{WORST}):
            points = [gap(h,rival,case=="capped") for h in hours]
            price,bound = price_bound(points,total)
            report.append(dict(case=case,competitor=rival,price=float(price),
                               price_exact=str(price),lower=float(bound),lower_exact=str(bound)))
            print(case,rival,round(float(price),6),round(float(bound),8))
    return hours,report


if __name__ == "__main__":
    hours,report = analyse()
    with (OUT/"e7_certificate.csv").open("w",encoding="utf8",newline="") as f:
        writer = DictWriter(f,fieldnames=report[0],lineterminator="\n")
        writer.writeheader()
        writer.writerows(report)
    optimal = {r["case"]: F(r["fraction"]) for r in rows("e8_optima")}
    for case in ("capped", "free"):
        jobs = [r for r in rows("e8_jobs") if r["case"] == case]
        groups = [r for r in rows("e8_counts") if r["case"] == case]
        direct, aggregated = witness(case, hours, jobs, groups, "sweep")
        assert direct == aggregated == optimal[case]
    # The two capped MILPs may choose different jobs at the same cost.
    for objective in witness("capped", hours, rows("e5_capped_selection"),
                             rows("e6_capped_counts"), "MILP"):
        assert abs(objective - optimal["capped"]) < F(1, 10**6)
