"""Tighten each hourly tariff to the grid of attainable integer loads.

Only the aggregate CSVs are needed. No action generator or competition evaluator is used.
"""
from argparse import ArgumentParser
from bisect import bisect_left
from fractions import Fraction
from math import gcd, floor, ceil
from time import perf_counter

import numpy as np
import pandas as pd

from e5_slot_transfers import OUT, POWER, tariffs, margins, solve


def problem():
    slots = pd.read_csv(OUT / "e5_inputs.csv", dtype=str)
    slots["slot"] = slots.slot.astype(int)
    groups = pd.read_csv(OUT / "e5_groups.csv")
    anchor = slots.groupby("slot").anchor.first().to_numpy(int)
    sizes = groups["size"].to_numpy()
    columns = np.zeros((len(anchor),len(groups)),dtype=np.int64)
    for row in groups.itertuples():
        columns[row.origin,row.group] = -row.power_ticks
        columns[row.destination,row.group] = row.power_ticks
    return slots, anchor, columns, sizes


def support(offset, change, sizes):
    """A bit at position k means offset_min + k*step can be attained in this slot alone."""
    low = int(offset+np.minimum(change,0)@sizes)
    step = gcd(*map(int,change)) or 1
    bits = 1
    for j in np.flatnonzero(change):
        for _ in range(sizes[j]):
            bits |= bits << (abs(int(change[j]))//step)
    return low, step, bits


def interpolate(tariff, levels, z):
    if z in tariff:
        return tariff[z]
    j = bisect_left(levels,z)
    a,b = levels[j-1:j+1]
    return tariff[a] + (tariff[b]-tariff[a])*(z-a)/(b-a)


def tighten(pieces, anchor, columns, sizes):
    reduced, profile = [], []
    for t, (ref, _, tariff) in enumerate(pieces):
        levels = sorted(tariff)
        low, step, bits = support(anchor[t],columns[t],sizes)
        assert Fraction(low,POWER) == levels[0]
        limit = floor((levels[-1]*POWER-low)/step)
        bits &= (1 << (limit+1))-1
        assert bits
        # Between two consecutive knots the objective is affine. Retain only
        # the first and last attainable load on that segment.
        keep = set()
        for z in levels:
            pos = (z*POWER-low)/step
            left = bits & ((1 << (floor(pos)+1))-1)
            right = bits >> ceil(pos)
            keep.add(left.bit_length()-1)
            if right:
                keep.add(ceil(pos)+(right & -right).bit_length()-1)
        xs = sorted(Fraction(low+k*step,POWER) for k in keep)
        y = {z:interpolate(tariff,levels,z) for z in xs}
        reduced.append((ref,None,y))
        profile.append(dict(slot=t,step=step,reachable=bits.bit_count(),knots=len(tariff),
                            retained=len(y),lowest_ticks=low,highest_ticks=low+step*(bits.bit_length()-1)))
    return reduced, profile


def evaluate(pieces, load):
    total = Fraction(0)
    for (_,_,tariff), value in zip(pieces, load):
        z = Fraction(int(value),POWER)
        assert min(tariff) <= z <= max(tariff)
        total += interpolate(tariff,sorted(tariff),z)
    return total


def main(case, bounds_only=False):
    slots, anchor, columns, sizes = problem()
    cap = int(slots.peak.iat[0]) if case == "capped" else int(slots.high.astype(int).max())
    original = tariffs(slots,cap)
    margins(original,Fraction(int(anchor.sum()),POWER),case)
    reduced, profile = tighten(original,anchor,columns,sizes)
    pd.DataFrame(profile).to_csv(OUT / f"e6_{case}_support.csv",index=False,lineterminator="\n")
    results = []
    for name, pieces, relax in [("continuous",original,True),("reachable",reduced,True),("integer",reduced,False)]:
        if not relax:
            # Preserve the two bounds before the much longer integer search.
            assert results[0]["objective"] <= results[1]["objective"] + 1e-6
            pd.DataFrame(results).to_csv(OUT / f"e6_{case}_bounds.csv", index=False, lineterminator="\n")
            if bounds_only:
                return
        start = perf_counter()
        outcome, integers, rows = solve(pieces,anchor,columns,sizes,relax_counts=relax)
        seconds = perf_counter()-start
        print(case,name,outcome.fun,outcome.mip_node_count,round(seconds,2),"seconds",flush=True)
        results.append(dict(case=case,model=name,variables=len(outcome.x),integers=integers,
                            constraints=rows,nodes=outcome.mip_node_count,
                            objective=outcome.fun,dual=outcome.mip_dual_bound,relative_gap=outcome.mip_gap))
    counts = np.rint(outcome.x[:len(sizes)]).astype(int)
    load = anchor + columns@counts
    assert (counts>=0).all() and (counts<=sizes).all() and max(load)<=cap
    exact = evaluate(original,load)
    assert exact == evaluate(reduced,load) and abs(float(exact)-outcome.fun)<1e-6
    assert results[1]["objective"] <= outcome.fun + 1e-6
    results[-1]["direct"] = float(exact)
    for name,frame in [("models",pd.DataFrame(results)),
                       ("counts",pd.DataFrame({"group":range(len(sizes)),"switched":counts}))]:
        frame.to_csv(OUT / f"e6_{case}_{name}.csv",index=False,lineterminator="\n")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--bounds-only", action="store_true", help="Skip the integer transfer search.")
    args = parser.parse_args()
    for case in ("capped","free"):
        main(case, args.bounds_only)
