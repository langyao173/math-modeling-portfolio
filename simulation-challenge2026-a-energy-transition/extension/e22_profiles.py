"""Year-by-year evidence on the E20 challenge, including an emissions identity."""
import numpy as np
import pandas as pd
from numba import njit, prange
from scipy.stats import qmc

from e20_opening import BASE, OUT, settings, annual, make, YEARS

FIELDS = ("electricity_twh", "direct_fuel_mtce", "spend_tn", "net_mt", "coal_mt", "gas_mt",
          "direct_mt", "curtailment_twh", "firm_gw", "solar_gw")


@njit(parallel=True, cache=True)
def trajectories(p, cases, short, long):
    ref = np.ones((YEARS, 12))
    rows = np.empty((len(cases), YEARS, 10))
    for i in prange(len(cases)):
        c = cases[i]
        b = annual(p, c, ref, YEARS)
        a = annual(p, c, short if c[0] < 6 else long, YEARS)
        d = a-b
        # Industrial emissions and the sink are the same in each paired scenario.
        # Infer the direct-fuel term as the residual after both thermal generators.
        for k in range(YEARS):
            for j in range(4):
                rows[i, k, j] = d[k, j]
            rows[i, k, 4] = p.intensity[0]*d[k, 5]
            rows[i, k, 5] = p.intensity[1]*d[k, 6]
            rows[i, k, 6] = d[k, 3]-rows[i, k, 4]-rows[i, k, 5]
            rows[i, k, 7] = d[k, 10]
            rows[i, k, 8] = d[k, 9]
            rows[i, k, 9] = d[k, 8]
            if k:
                for j in range(8):
                    rows[i, k, j] += rows[i, k-1, j]
    return rows


def main():
    p = settings()
    sample = qmc.Sobol(3, seed=879421, scramble=True).random_base2(15)
    challenge = pd.read_csv(OUT/"e20_summary.csv").query("sample=='challenge' and through==2070")
    j = int(challenge.loc[challenge.start == "conditional", "id"].item())
    lines = []
    for label, short, long in [("unchanged", BASE, BASE), ("conditional", make(0, [j])[0], make(1, [j])[0])]:
        for cell in range(11):
            cases = np.column_stack([np.full(len(sample), cell), sample])
            r = trajectories(p, cases, short, long)
            assert np.allclose(r[:, :, 4:7].sum(axis=2), r[:, :, 3], rtol=0, atol=1e-7)
            for h in range(YEARS):
                s = r[:, h, :]
                worst = int(s[:, 3].argmax())
                z = dict(policy=label, cell=cell, year=h+2025, count=len(s),
                         debt=(s[:, 3] > 1e-6).sum(), worst_point=worst)
                for tag, values in [("mean", s.mean(0)), ("max", s.max(0)), ("at_max_net", s[worst])]:
                    z.update({tag+"_"+field: value for field, value in zip(FIELDS, values)})
                lines.append(z)
    frame = pd.DataFrame(lines)
    for study in challenge.itertuples():
        tab = frame[frame.policy == study.start]
        assert abs(tab.max_net_mt.max()-study.prefix_cumulative_net_mt) < 1e-7
        assert abs(tab.query("year==2070").max_net_mt.max()-study.terminal_cumulative_net_mt) < 1e-7
    frame.to_csv(OUT/"e22_profiles.csv", index=False, float_format="%.15g", lineterminator="\n")
    print(frame.query("year in (2032,2040,2060,2070)").groupby(["policy", "year"])[
        ["mean_net_mt", "mean_coal_mt", "mean_gas_mt", "mean_direct_mt"]].mean().round(1))


if __name__ == "__main__":
    main()
