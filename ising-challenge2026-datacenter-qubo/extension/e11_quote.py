"""Quote a schedule at any power cap and nonnegative price per kW of peak.

Run without arguments to build the compact menu. Only the Python standard
library and E5, E8 and E10 tables are required.
"""
from argparse import ArgumentParser
from csv import DictWriter
from fractions import Fraction as F
from math import floor
from pathlib import Path

from e7_energy_certificate import OUT, UNIT, WORST, cost, read, rows

TICKS = UNIT//1000
CENT = F(1,100)


def records():
    data = []
    for r in rows("e10_intervals"):
        data.append((int(r["cap"]),int(r["peak"]),F(r["exact"]),F(r["lower"])))
    assert all(p<=c and lb<=v<=lb+CENT for c,p,v,lb in data)
    assert all(a[0]<b[0] and a[3]>=b[3] for a,b in zip(data,data[1:]))
    assert data[0][0]==int(rows("e9_tiebreak")[0]["least_feasible"])
    assert data[-1][2]==F(next(r["fraction"] for r in rows("e8_optima") if r["case"]=="free"))
    return data


def compress(data):
    # At the first uncovered tick take the cheapest feasible recorded plan.
    # No other recorded plan can extend farther under the same lower bounds.
    by_peak = sorted(data,key=lambda row:row[1])
    j,stop = 0,-1
    best = None
    start = data[0][0]
    while True:
        while j<len(by_peak) and by_peak[j][1]<=start:
            cap,peak,value,_ = by_peak[j]
            best = min(best,(value,peak,cap)) if best else (value,peak,cap)
            j += 1
        value,peak,cap = best
        while stop+1<len(data) and value-data[stop+1][3]<=CENT:
            stop += 1
        assert stop>=0 and data[stop][0]>=start
        end,_,_,lb = data[stop]
        final = stop==len(data)-1
        assert 0<=value-lb<=CENT
        yield dict(first_tick=start,last_tick=None if final else end,plan=cap,peak=peak,
                   cost=float(value),bound_at=end,gap=float(value-lb))
        if final:
            return
        start = end+1


def choose(data,limit,price):
    """Minimise the exact cost of a recorded schedule plus its demand charge."""
    if limit<data[0][0]:
        raise ValueError(f"At least {data[0][0]/TICKS:.6f} kW is needed to run every job")
    if price<0:
        raise ValueError("The price per kW must be nonnegative")
    return min((v+price*F(p,TICKS),p,c,v) for c,p,v,_ in data if p<=limit)


def recover(counts, groups, jobs, hours):
    load = [int(h[WORST]["anchor"]) for h in hours]
    chosen = {}
    extra = 0
    for group,actions in zip(groups,jobs,strict=True):
        k = int(counts["g"+group["group"]])
        assert 0<=k<=len(actions)==int(group["size"])
        shift = k*int(group["power_ticks"])
        load[int(group["origin"])] -= shift
        load[int(group["destination"])] += shift
        for delta,job,action in actions[:k]:
            extra += delta
            chosen[job] = action
    assert extra<=10**6 and sum(load)==444424704
    totals = {s:sum(cost(h[s],F(v,UNIT)) for h,v in zip(hours,load)) for s in hours[0]}
    assert max(totals,key=totals.get)==WORST
    value = sum(hours[0][s]["weight"]*v for s,v in totals.items())+max(totals.values())
    return chosen,load,value


def job_data():
    groups = rows("e5_groups")
    jobs = [[] for _ in groups]
    base = {}
    for r in rows("e5_jobs"):
        base[r["job"]] = r["base"]
        if r["alternative"]:
            jobs[int(r["group"])].append((int(r["delta_cost"]),r["job"],r["alternative"]))
    return base,groups,list(map(sorted,jobs)),read()


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("cap_kw", nargs="?",type=F)
    parser.add_argument("--price",type=F,default=F(0),help="USD per kW of attained peak")
    parser.add_argument("--output",type=Path,help="Write job and action IDs to a new CSV")
    args = parser.parse_args()
    data = records()
    if args.cap_kw is None:
        if args.output or args.price:
            parser.error("Supply a peak cap in kW for a quote")
        table = list(compress(data))
        with (OUT/"e11_offers.csv").open("w",encoding="utf8",newline="") as f:
            writer = DictWriter(f,fieldnames=table[0],lineterminator="\n")
            writer.writeheader()
            writer.writerows(table)
        print(len(table),"offers, largest certified gap in USD",max(r["gap"] for r in table))
        return
    try:
        total,peak,plan,value = choose(data,floor(args.cap_kw*TICKS),args.price)
    except ValueError as error:
        parser.error(str(error))
    counts = next(r for r in rows("e10_plans") if int(r["cap"])==plan)
    base,groups,jobs,hours = job_data()
    changes,load,verified = recover(counts,groups,jobs,hours)
    assert max(load)==peak and verified==value
    print(f"Peak {peak/TICKS:.6f} kW, risk cost USD {float(value):.9f}, "
          f"with peak charge USD {float(total):.9f}")
    print("Hourly kW"," ".join(f"{z/TICKS:.6f}" for z in load))
    if args.output:
        with args.output.open("x",encoding="utf8",newline="") as f:
            writer = DictWriter(f,fieldnames=["job_id","action_id"],lineterminator="\n")
            writer.writeheader()
            for j,a in base.items():
                writer.writerow(dict(job_id=j,action_id=changes.get(j,a)))


if __name__ == "__main__":
    main()
