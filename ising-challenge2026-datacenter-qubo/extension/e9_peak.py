"""Minimum feasible peak and the peak tie-break at the optimal risk cost."""
from bisect import bisect_left
from csv import DictWriter
from fractions import Fraction as F
from itertools import product
from math import ceil

from e8_cut_sweep import OUT, WORST, analyse, recover, rows, solve, transfers


def feasible(anchors, arcs, limit):
    # For a fixed vector of transfers reaching beyond this hour, the least
    # arrival at this hour is sufficient. There is no minimum load to meet.
    n = len(anchors)
    state = {(0,)*(n-1): 0}
    for t,base in enumerate(anchors):
        if t==n-1:
            return any(base+z<=limit for z in state.values())
        adjacent = [f for f,_ in arcs.get((t,t+1), [(0,())])]
        longer = [e for e in arcs if e[0]==t and e[1]>t+1]
        new = {}
        for flows in product(*([x for x,_ in arcs[e]] for e in longer)):
            offset = base-sum(flows)-limit
            for remaining,x in state.items():
                j = bisect_left(adjacent,x+offset)
                if j==len(adjacent):
                    continue
                later = list(remaining[1:])
                for e,z in zip(longer, flows):
                    later[e[1]-t-2] += z
                key = tuple(later)
                arrival = adjacent[j]+remaining[0]
                if key not in new or arrival<new[key]:
                    new[key] = arrival
        state = new


def minimum(anchors, arcs):
    low = ceil(F(sum(anchors),len(anchors)))-1
    high = max(anchors)
    while high-low>1:
        mid = (high+low)//2
        if feasible(anchors,arcs,mid):
            high = mid
        else:
            low = mid
    assert feasible(anchors,arcs,high) and not feasible(anchors,arcs,high-1)
    return high


def main():
    hours, _ = analyse()
    groups = [{k:int(v) for k,v in row.items()} for row in rows("e5_groups")]
    arcs, pairs = transfers(groups)
    anchors = [int(h[WORST]["anchor"]) for h in hours]
    least = minimum(anchors,arcs)
    submitted = int(hours[0][WORST]["peak"])
    ref = {r["case"]:r for r in rows("e8_optima")}
    free = int(ref["free"]["peak_ticks"])
    optimum = F(ref["free"]["fraction"])
    prices, plans = {}, {}
    print("lowest capacity, submitted and free peaks",least,submitted,free,flush=True)

    def assess(cap):
        if cap not in prices:
            restricted = [{**h,WORST:dict(h[WORST],peak=F(cap))} for h in hours]
            value, choice, _ = solve(restricted,arcs,True)
            exact, counts, _, actual, _ = recover(restricted,choice,pairs,True)
            assert exact==value and actual<=cap and exact>=optimum
            prices[cap] = (value,int(actual))
            plans[cap] = counts
            print(cap,int(actual),float(value),float(value-optimum),flush=True)
        return prices[cap]

    def threshold(tolerance):
        lo,hi = least-1,free
        # First try excluding the observed peak by the smallest possible unit.
        while hi-lo>1:
            mid = hi-1 if hi==free else (lo+hi)//2
            value,actual = assess(mid)
            if value<=optimum+tolerance:
                hi = actual
            else:
                if mid==free-1:
                    return free
                lo = mid
        return hi

    records = []
    for tol in (F(0),F(1,10**6)):
        best = threshold(tol)
        value,actual = assess(best)
        assert actual==best and value<=optimum+tol
        if best>least:
            worse,_ = assess(best-1)
            assert worse>optimum+tol
        records.append(dict(least_feasible=least,tolerance=str(tol),least_at_cost=best,
                            cost=float(value),disallowed_cost=float(worse) if best>least else "infeasible"))
        print(records[-1],flush=True)
    # A pre-specified grid between the minimum, submission and unrestricted peak.
    for x,y in [(least,submitted),(submitted,free)]:
        for i in range(9):
            assess(x+(y-x)*i//8)
    assert prices[submitted][0]==F(ref["capped"]["fraction"])
    assert prices[free][0]==optimum and prices[least][1]==least
    summary, decisions = [], []
    last = None
    for cap,(obj,actual) in sorted(prices.items()):
        assert last is None or obj<=last
        summary.append(dict(cap=cap,peak=actual,cost=float(obj),premium=float(obj-optimum),fraction=str(obj)))
        decisions.extend(dict(cap=cap,group=g,switched=k) for g,k in sorted(plans[cap].items()))
        last = obj
    for name, table in [("tiebreak", records), ("prices",summary), ("counts",decisions)]:
        with (OUT/f"e9_{name}.csv").open("w",encoding="utf8",newline="") as f:
            dest = DictWriter(f,fieldnames=table[0],lineterminator="\n")
            dest.writeheader()
            dest.writerows(table)


if __name__ == "__main__":
    main()
