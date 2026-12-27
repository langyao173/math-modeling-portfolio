"""Exact chronological scheduling by sweeps over transfers crossing an hour boundary.

Uses only Python integers in the dynamic program. Prices and breakpoints are
the exact rationals encoded in e5_inputs.csv. Run at the project root.
"""
from array import array
from collections import defaultdict, deque
from csv import DictWriter
from fractions import Fraction as F
from itertools import product
from math import ceil, floor, lcm, prod

from e7_energy_certificate import OUT, UNIT, WORST, analyse, cost, rows


def transfers(groups):
    """Orient edges forward in time. A physical move to an earlier hour is negative."""
    pairs = defaultdict(list)
    for g in groups:
        a, b = g["origin"], g["destination"]
        pairs[tuple(sorted((a,b)))].append(g)
    arcs = {}
    for edge, members in sorted(pairs.items()):
        possible = {}
        for counts in product(*(range(g["size"]+1) for g in members)):
            flow = sum(x*g["power_ticks"]*(1 if g["origin"]<g["destination"] else -1)
                       for g,x in zip(members,counts))
            possible.setdefault(flow, counts)
        arcs[edge] = sorted(possible.items())
    return arcs, pairs


def tariff(hour, capped):
    """Return inclusive integer intervals and affine costs in units of shifted ticks."""
    w = hour[WORST]
    low, high, base = w["low"], w["high"], w["anchor"]
    if capped:
        high = min(high, w["peak"])
    assert low <= high and base.denominator == 1
    knots = {low, high}
    for row in hour.values():
        for z in (row["renewable"], row["reference"], row["reference"]-row["target"]):
            if low < z*UNIT < high:
                knots.add(z*UNIT)

    def price(ticks):
        terms = {s:cost(r,ticks/UNIT) for s,r in hour.items()}
        return terms[WORST]+sum(r["weight"]*terms[s] for s,r in hour.items())

    if low==high:
        return [(int(low-base),int(low-base),F(0),price(low))]
    segments = []
    xs = sorted(knots)
    for a,b in zip(xs,xs[1:]):
        lo, hi = ceil(a-base), floor(b-base)
        if lo<=hi:
            slope = (price(b)-price(a))/(b-a)
            segments.append((lo,hi,slope,price(a)-slope*(a-base)))
    return segments


def strides(edges, arcs):
    """A mixed-radix index of the flows on a cut."""
    step, size = {}, 1
    for e in edges:
        step[e] = size
        size *= len(arcs[e])
    return step, size


def incident(edges, arcs, step):
    # Sorted by signed sum. Individual arc indices are retained for the next cut.
    entries = [(0,0)]
    for e in edges:
        entries = [(z+flow, addr+i*step[e]) for i,(flow,_) in enumerate(arcs[e])
                   for z,addr in entries]
    return sorted(entries)


def sweep(incoming, outgoing, segments, offset, best, parent):
    """Minimise D(x) + c(x-y) for all y with a sliding minimum on each affine piece."""
    for lo,hi,slope,intercept in segments:
        q = deque()
        left = 0
        for y,index in outgoing:
            while left < len(incoming) and incoming[left][0] <= y+hi:
                x, value, origin = incoming[left]
                key = value+slope*x
                while q and q[-1][1] >= key:
                    q.pop()
                q.append((x,key,origin))
                left += 1
            while q and q[0][0] < y+lo:
                q.popleft()
            if q:
                idx = index+offset
                val = q[0][1]+intercept-slope*y
                if best[idx] is None or val < best[idx]:
                    best[idx], parent[idx] = val, q[0][2]


def solve(hours, arcs, capped):
    pieces = [tariff(h,capped) for h in hours]
    denominator = lcm(*(x.denominator for group in pieces for r in group for x in r[2:]))
    prev, values = {}, [0]
    back, profile = [], []
    for t, costs in enumerate(pieces):
        lines = [(lo, hi, int(a*denominator), int(b*denominator)) for lo,hi,a,b in costs]
        through = [e for e in prev if e[1]>t]
        start = [e for e in arcs if e[0]==t]
        end = [e for e in prev if e[1]==t]
        step, size = strides(through+start, arcs)
        past = incident(end, arcs, prev)
        future = incident(start, arcs, step)
        best, parent = [None]*size, array("i", [-1])*size
        blocks = prod(len(arcs[e]) for e in through)
        for fixed in product(*(range(len(arcs[e])) for e in through)):
            old = sum(prev[e]*i for e,i in zip(through,fixed))
            new = sum(step[e]*i for e,i in zip(through,fixed))
            incoming = [(x,values[old+i],old+i) for x,i in past if values[old+i] is not None]
            if incoming:
                sweep(incoming, future, lines, new, best, parent)
        profile.append(dict(slot=t, pieces=len(lines), blocks=blocks, states=size,
                            reachable=size-best.count(None), dense_pairs=blocks*len(past)*len(future),
                            sweep_bound=blocks*len(lines)*(len(past)+len(future))))
        back.append((parent,step,start))
        prev, values = step, best
    assert len(values)==1 and values[0] is not None
    selected, at = {}, 0
    for parent,step,start in reversed(back):
        for e in start:
            selected[e] = arcs[e][(at//step[e]) % len(arcs[e])]
        at = parent[at]
        assert at >= 0
    assert at==0 and selected.keys()==arcs.keys()
    return F(values[0],denominator), selected, profile


def recover(hours, choice, pairs, capped):
    counts = {}
    load = [h[WORST]["anchor"] for h in hours]
    for e,(flow,vector) in choice.items():
        moved = 0
        for g,k in zip(pairs[e], vector, strict=True):
            assert 0<=k<=g["size"]
            counts[g["group"]] = k
            ticks = k*g["power_ticks"]
            load[g["origin"]] -= ticks
            load[g["destination"]] += ticks
            moved += ticks if g["origin"]==e[0] else -ticks
        assert moved==flow
    assert sum(load)==444424704
    assert all(h[WORST]["low"]<=x<=h[WORST]["high"] for h,x in zip(hours,load))
    if capped:
        assert max(load)<=hours[0][WORST]["peak"]
    totals = {s:sum(cost(h[s],z/UNIT) for h,z in zip(hours,load)) for s in hours[0]}
    assert max(totals,key=totals.get)==WORST
    exact = sum(hours[0][s]["weight"]*v for s,v in totals.items())+max(totals.values())
    jobs = rows("e5_jobs")
    schedule = {r["job"]:r["base"] for r in jobs}
    extra = 0
    for g,k in counts.items():
        candidates = sorted((int(j["delta_cost"]),j["job"],j["alternative"])
                            for j in jobs if int(j["group"])==g)
        assert len(candidates)>=k
        for amount,job,action in candidates[:k]:
            assert action
            extra += amount
            schedule[job] = action
    assert extra <= 10**6 and len(schedule)==len(jobs)
    return exact, counts, schedule, max(load), extra


def main():
    hours, _ = analyse()
    groups = [{k:int(v) for k,v in row.items()} for row in rows("e5_groups")]
    arcs, pairs = transfers(groups)
    results, profiles, decisions, orders = [], [], [], []
    for case in ("capped","free"):
        capped = case=="capped"
        value, choice, profile = solve(hours,arcs,capped)
        exact, counts, schedule, peak, extra = recover(hours,choice,pairs,capped)
        assert value == exact
        row = dict(case=case,objective=float(value),fraction=str(value),peak_ticks=int(peak),
                   extra_micro_usd=extra,switched=sum(counts.values()),arcs=len(arcs),
                   boundary_states=max(r["states"] for r in profile),
                   dense_pairs=sum(r["dense_pairs"] for r in profile),
                   sweep_bound=sum(r["sweep_bound"] for r in profile))
        print(row,flush=True)
        results.append(row)
        profiles.extend(dict(case=case,**r) for r in profile)
        decisions.extend(dict(case=case,group=g,switched=k) for g,k in sorted(counts.items()))
        orders.extend(dict(case=case,job_id=j,action_id=a) for j,a in schedule.items())
    for name, records in [("optima",results), ("cuts",profiles), ("counts",decisions), ("jobs",orders)]:
        with (OUT/f"e8_{name}.csv").open("w",encoding="utf8",newline="") as f:
            output = DictWriter(f,fieldnames=records[0],lineterminator="\n")
            output.writeheader()
            output.writerows(records)


if __name__ == "__main__":
    main()
