"""Near-optimal schedules for every possible peak capacity, in one table.

A fixed-point lower envelope accelerates the E8 dynamic program. Each returned
schedule is priced again with the original rational tariffs. No approximation
is made in the job assignments, peak, or the published cost of a plan.
"""
from csv import DictWriter
from fractions import Fraction as F
from itertools import product
from math import floor

from numba import njit
import numpy as np

from e8_cut_sweep import OUT, WORST, analyse, incident, recover, rows, strides, tariff, transfers

SCALE = 10**15
INF = 1 << 62
TOL = F(1,100)


def layers(hours, arcs):
    prev = {}
    stages = []
    error, max_value = 0, 0
    for t,h in enumerate(hours):
        crossing = [e for e in prev if e[1]>t]
        end = [e for e in prev if e[1]==t]
        start = [e for e in arcs if e[0]==t]
        step,size = strides(crossing+start,arcs)
        left = incident(end,arcs,prev)
        right = incident(start,arcs,step)
        blocks = [(sum(prev[e]*i for e,i in zip(crossing,fixed)),
                   sum(step[e]*i for e,i in zip(crossing,fixed)))
                  for fixed in product(*(range(len(arcs[e])) for e in crossing))]
        lines = []
        for lo,hi,m,c in tariff(h,False):
            # Round the value at the left endpoint and the slope downwards.
            slope = floor(SCALE*m)
            intercept = floor(SCALE*(m*lo+c))-lo*slope
            lines.append((lo,hi,slope,intercept))
        error += max(hi-lo+1 for lo,hi,_,_ in lines)
        # Bound even partial sums in the deque before casting to int64.
        span = max(abs(x) for x,_ in left)+max(abs(y) for y,_ in right)
        max_value += max(abs(m)*span+abs(c) for _,_,m,c in lines)
        assert max_value < INF and size < 2**31
        data = tuple(np.asarray(z,dtype=np.int64) for z in (left,right,blocks,lines))
        stages.append((int(h[WORST]["anchor"]), size, step, start, data))
        prev = step
    return stages,F(error,SCALE)


@njit
def step64(values, size, limit, left, right, blocks, lines):
    best = np.full(size,INF,np.int64)
    parent = np.full(size,-1,np.int32)
    qx = np.empty(len(left),np.int64)
    qval = np.empty(len(left),np.int64)
    qindex = np.empty(len(left),np.int32)
    for a,b in blocks:
        for lo,hi,slope,intercept in lines:
            hi = min(hi,limit)
            if lo>hi:
                continue
            first = last = pos = 0
            for y,j in right:
                while pos<len(left) and left[pos,0]<=y+hi:
                    x = left[pos,0]
                    old = a+left[pos,1]
                    pos += 1
                    if values[old]==INF:
                        continue
                    val = values[old]+slope*x
                    while first<last and qval[last-1]>=val:
                        last -= 1
                    qx[last], qval[last], qindex[last] = x,val,old
                    last += 1
                while first<last and qx[first]<y+lo:
                    first += 1
                if first<last:
                    v = qval[first]+intercept-slope*y
                    if v<best[b+j]:
                        best[b+j],parent[b+j] = v,qindex[first]
    return best,parent


def solve(cap,stages,hours,arcs,pairs,error):
    values = np.zeros(1,dtype=np.int64)
    parents = []
    for anchor,size,step,start,data in stages:
        values,back = step64(values,size,cap-anchor,*data)
        parents.append((back,step,start))
    assert len(values)==1 and values[0]!=INF
    lower = F(int(values[0]),SCALE)
    choice,at = {},0
    for back,step,start in reversed(parents):
        for e in start:
            choice[e] = arcs[e][(at//step[e]) % len(arcs[e])]
        at = int(back[at])
        assert at>=0
    assert at==0
    exact, counts, _, peak, _ = recover(hours,choice,pairs,False)
    assert peak<=cap and lower<=exact<=lower+error
    return lower,exact,int(peak),counts


def intervals(samples):
    """On [a,b), the price at a is feasible and the lower bound at b is valid."""
    keys = sorted(samples)
    for a,b in zip(keys,keys[1:]):
        # In a one-tick interval only a is attainable.
        proof = b if b>a+1 else a
        gap = samples[a][1]-samples[proof][0]
        yield a,b,proof,gap
    last = keys[-1]
    yield last,None,last,samples[last][1]-samples[last][0]


def cover(samples, assess):
    # Every split inserts at least one new integer point. Use the peak actually
    # reached at the upper end to avoid bisecting an already covered plateau.
    while True:
        todo = []
        for a,b,_,gap in intervals(samples):
            if gap>TOL:
                assert b is not None and b-a>=2
                peak = samples[b][2]
                assert peak>a
                middle = (a+peak)//2
                todo.append(max(a+1,middle))
        if not todo:
            return
        for cap in todo:
            samples[cap] = assess(cap)
        print("priced limits", len(samples), "new", len(todo),flush=True)


def main():
    hours,_ = analyse()
    groups = [{k:int(v) for k,v in row.items()} for row in rows("e5_groups")]
    arcs,pairs = transfers(groups)
    stages,error = layers(hours,arcs)
    print("fixed-point error bound",float(error),flush=True)
    assert error<TOL
    def assess(cap):
        return solve(cap,stages,hours,arcs,pairs,error)

    samples = {}
    for r in rows("e9_prices"):
        cap = int(r["cap"])
        samples[cap] = assess(cap)
        lo,hi,_,_ = samples[cap]
        assert lo<=F(r["fraction"])<=hi
    first,last = min(samples),max(samples)
    optimum = F(next(r for r in rows("e8_optima") if r["case"]=="free")["fraction"])
    assert first==int(rows("e9_tiebreak")[0]["least_feasible"])
    # The last recommendation must work for any larger peak.
    assert samples[last][1]==optimum
    cover(samples,assess)
    certificates,plans = [],[]
    for cap,b,proof,gap in intervals(samples):
        lb,price,peak,counts = samples[cap]
        assert 0<=gap<=TOL and peak<=cap
        certificates.append(dict(cap=cap,until_exclusive=b,peak=peak,price=float(price),
                                 exact=str(price),lower=str(lb),bound_at=proof,gap=str(gap),gap_usd=float(gap)))
        plans.append({"cap":cap,**{f"g{i}":counts[i] for i in range(len(groups))}})
    for name,table in [("intervals",certificates),("plans",plans)]:
        with (OUT/f"e10_{name}.csv").open("w",encoding="utf8",newline="") as f:
            writer = DictWriter(f,fieldnames=table[0],lineterminator="\n")
            writer.writeheader()
            writer.writerows(table)
    print(len(plans),"plans. Largest upper bound",max(r["gap_usd"] for r in certificates))


if __name__ == "__main__":
    main()
