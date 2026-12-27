"""An exact aggregate MILP for the competition instance, using energy conservation."""
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix

OUT = Path(__file__).resolve().parents[1] / "results/extension"
WORST = "green_short_peak_price"
POWER = 10**9  # integer ticks per MW
MONEY = 10**6  # integer ticks per dollar


def instance():
    from e3_aligned_energy import load_instance

    problem = load_instance()
    actions = problem.actions.loc[~problem.actions.is_dummy].sort_values(["job_id", "action_id"]).reset_index(drop=True)
    jobs, starts = np.unique(actions.job_id.to_numpy(), return_index=True)
    ends = np.r_[starts[1:], len(actions)]
    power = np.vstack(actions._power)*POWER
    cost = actions.action_cost.to_numpy()*MONEY
    np.testing.assert_allclose(power, np.rint(power), rtol=0, atol=1e-6)
    np.testing.assert_allclose(cost, np.rint(cost), rtol=0, atol=1e-5)
    power, cost = np.rint(power).astype(np.int64), np.rint(cost).astype(np.int64)
    base = np.array([a+cost[a:b].argmin() for a,b in zip(starts, ends)])
    allowance = int(round(problem.action_cost_guard_usd*MONEY)) - cost[base].sum()
    extra = cost - np.repeat(cost[base], ends-starts)
    viable = extra <= allowance
    assert np.maximum.reduceat(extra*viable, starts).sum() <= allowance
    groups = defaultdict(list)
    mapping = []
    for j, (a, b) in enumerate(zip(starts, ends)):
        other = [i for i in range(a,b) if viable[i] and i != base[j]]
        assert len(other) <= 1
        row = dict(job=jobs[j], base=actions.action_id[base[j]], alternative="", group=-1, delta_cost=0)
        if other:
            i = other[0]
            change = power[i]-power[base[j]]
            assert np.count_nonzero(change) == 2 and change.sum() == 0
            groups[tuple(change)].append((int(extra[i]), j, i))
            row.update(alternative=actions.action_id[i], delta_cost=extra[i])
        mapping.append(row)
    for idx, members in enumerate(groups.values()):
        for _, j, _ in members:
            mapping[j]["group"] = idx
    columns = np.array(list(groups)).T
    sizes = np.array([len(group) for group in groups.values()])
    anchor = power[base].sum(axis=0)
    low = anchor + np.minimum(columns, 0) @ sizes
    high = anchor + np.maximum(columns, 0) @ sizes
    ass = actions.set_index("action_id").loc[problem.incumbent.action_id.astype(str)]
    cap = int(np.rint(np.vstack(ass._power).sum(axis=0).max()*POWER))
    ev = problem.evaluator
    data = ev.recourse_inputs(problem.site, problem.reference_load_mw)
    scenarios = ev.recourse_scenarios(len(anchor))
    params = []
    for sc in scenarios:
        for t, ref in enumerate(problem.reference_load_mw):
            params.append(dict(slot=t, scenario=sc["name"], weight=str(sc["probability"]),
                renewable=str(data["base_green_mw"][t]*sc["renewable_factor"][t]),
                price=str(data["lmp"][t]*sc["price_factor"][t]),
                target=str(data["flex_target_base"][t]*sc["flex_factor"]),
                penalty=str(data["penalty_short"][t]), reference=str(ref),
                low=low[t], high=high[t], anchor=anchor[t], peak=cap))
    slots = pd.DataFrame(params)
    structural = dict(jobs=len(jobs), real=len(cost), alternatives=int(viable.sum()-len(jobs)),
                      eliminated=int((~viable).sum()), groups=len(groups), guard_micro_usd=allowance,
                      max_extra_micro_usd=np.maximum.reduceat(extra*viable, starts).sum(),
                      energy_ticks=anchor.sum(), peak_ticks=cap)
    columns_table = [dict(group=g, size=sizes[g], origin=np.argmin(d), destination=np.argmax(d),
                          power_ticks=max(d)) for g,d in enumerate(columns.T)]
    for name, frame in [("inputs", slots), ("jobs", pd.DataFrame(mapping)), ("groups", pd.DataFrame(columns_table)),
                        ("structure", pd.DataFrame([structural]))]:
        frame.to_csv(OUT / f"e5_{name}.csv", index=False, lineterminator="\n")
    return problem, actions, base, groups, columns, sizes, anchor, power, cost, slots, cap


def hourly_cost(line, z):
    return (line["price"]*max(0, z-line["renewable"]) + 5*max(0, line["renewable"]-z)
            + line["penalty"]*max(0, line["target"]-max(0, line["reference"]-z)))


def tariffs(slots, cap):
    """Use rational knots for both the scenario bound and the linear pieces."""
    pieces = []
    for _, df in slots.groupby("slot"):
        lines = {r.scenario: {k:Fraction(getattr(r,k)) for k in
                              ("weight", "renewable", "price", "target", "penalty", "reference")}
                 for r in df.itertuples()}
        assert min(row["weight"] for row in lines.values()) >= Fraction(1,20)
        assert sum(row["weight"] for row in lines.values()) == 1
        lo = Fraction(int(df.low.iat[0]), POWER)
        hi = Fraction(min(int(df.high.iat[0]), cap), POWER)
        ref = lines[WORST]["reference"]
        assert lo <= hi
        knots = {lo, hi}
        for row in lines.values():
            for z in [row["renewable"], ref-row["target"], ref]:
                if lo < z < hi:
                    knots.add(z)
        values = {z: {key:hourly_cost(line,z) for key,line in lines.items()} for z in sorted(knots)}
        tariff = {z:sum(row["weight"]*v[k] for k,row in lines.items())+v[WORST] for z,v in values.items()}
        pieces.append((ref, values, tariff))
    return pieces


def margins(pieces, energy, name):
    # A constant transfer price suffices. These multipliers were chosen on this instance.
    slopes = {"nominal":43, "high_green_low_price":71, "evening_stress":26, "solar_midday_shortfall":30}
    rows = []
    for other, slope in slopes.items():
        def bound(v):
            return v*energy+sum(min(y[WORST]-y[other]-v*z for z,y in costs.items()) for _,costs,_ in pieces)
        value = bound(slope)
        assert value > 0
        rows.append(dict(case=name, competitor=other, slope=slope, box=float(bound(0)),
                         lower=float(value), numerator=value.numerator, denominator=value.denominator))
    return rows


def solve(pieces, anchor, columns, sizes, *, relax_counts=False):
    """Disaggregate each hour into the two convex pieces on either side of the reference."""
    objective = [0.]*len(sizes)
    bounds = list(map(float, sizes))
    integer = [int(not relax_counts)]*len(sizes)
    rows, lower, upper = [], [], []

    def variable(weight=0., binary=False):
        objective.append(weight)
        bounds.append(1. if binary else np.inf)
        integer.append(int(binary))
        return len(objective)-1

    def row(coefficients, lo, hi):
        rows.append(coefficients)
        lower.append(float(lo))
        upper.append(float(hi))

    # Scale loads to kW, so action coefficients stay well above the LP zero tolerance.
    for t, (ref, _, values) in enumerate(pieces):
        levels = sorted(values)
        ranges = [levels]
        if levels[0] < ref < levels[-1]:
            side = variable(binary=True)
            ranges = [[z for z in levels if z <= ref], [z for z in levels if z >= ref]]
        balance = {j: -float(columns[t,j])/1e6 for j in np.flatnonzero(columns[t])}
        for k, knots in enumerate(ranges):
            load, price = variable(), variable(1.)
            balance[load] = 1.
            # The branch mass is intercept + multiplier * side.
            intercept, multiplier = (1, 0) if len(ranges) == 1 else (1-k, 2*k-1)
            for z, direction in [(knots[0],1), (knots[-1],-1)]:
                term = {load:direction}
                if multiplier:
                    term[side] = -direction*multiplier*float(z)*1000
                row(term, direction*intercept*float(z)*1000, np.inf)
            lines = [((values[b]-values[a])/(b-a), a) for a,b in zip(knots, knots[1:])]
            if not lines:
                lines = [(0, knots[0])]
            assert all(a <= b for (a,_),(b,_) in zip(lines,lines[1:]))
            for slope, z in lines:
                cut = float(values[z]-slope*z)
                term = {price:1., load:-float(slope)/1000}
                if multiplier:
                    term[side] = -cut*multiplier
                row(term, intercept*cut, np.inf)
        row(balance, anchor[t]/1e6, anchor[t]/1e6)
    i,j,x = zip(*((i,j,x) for i,r in enumerate(rows) for j,x in r.items()))
    matrix = csr_matrix((x,(i,j)), shape=(len(rows),len(objective)))
    print("MILP dimensions", matrix.shape, "integer", sum(integer), flush=True)
    opt = milp(objective, integrality=integer, bounds=Bounds(0,bounds),
               constraints=LinearConstraint(matrix, lower, upper), options={"mip_rel_gap":0.})
    if not opt.success:
        raise ValueError(opt.message)
    return opt, sum(integer), len(rows)


def main(case):
    problem, actions, base, groups, columns, sizes, anchor, power, cost, slots, peak = instance()
    cap = peak if case == "capped" else int(slots.high.max())
    pieces = tariffs(slots, cap)
    rows = margins(pieces, Fraction(int(anchor.sum()),POWER),case)
    pd.DataFrame(rows).to_csv(OUT / f"e5_{case}_bounds.csv",index=False,lineterminator="\n")
    print(case, [round(r["lower"],4) for r in rows],flush=True)
    result, integers, constraints = solve(pieces, anchor, columns, sizes)
    x = np.rint(result.x[:len(groups)]).astype(int)
    selected = base.copy()
    for n, members in zip(x,groups.values()):
        for _,j,i in sorted(members)[:n]:
            selected[j] = i
    load = power[selected].sum(axis=0)
    assert np.array_equal(load,anchor+columns@x) and load.max() <= cap
    assert cost[selected].sum() <= round(problem.action_cost_guard_usd*MONEY)
    outcome = problem.evaluator.evaluate_recourse(load/POWER, problem.reference_load_mw, problem.site, alpha=.95)
    actual = outcome["expected_recourse_cost_usd"] + outcome["cvar_recourse_cost_usd"]
    assert abs(actual-result.fun) < 1e-5
    summary = dict(case=case, variables=len(result.x), integers=integers, constraints=constraints,
                   nodes=result.mip_node_count, solver=result.fun, bound=result.mip_dual_bound,
                   relative_gap=result.mip_gap, evaluated=actual, peak_mw=load.max()/POWER,
                   action_cost=cost[selected].sum()/MONEY, switched=int((selected!=base).sum()))
    print(summary,flush=True)
    pd.DataFrame([summary]).to_csv(OUT / f"e5_{case}.csv",index=False,lineterminator="\n")
    actions.loc[selected, ["job_id","action_id"]].to_csv(OUT / f"e5_{case}_selection.csv",index=False,lineterminator="\n")


if __name__ == "__main__":
    for case in ("capped","free"):
        main(case)
