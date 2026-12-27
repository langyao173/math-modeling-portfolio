"""Fast annual paths for the E17 policy experiment.

Specialization of support_material/src/v6_annual.py to the E5 policy case,
including its observed commissioning queue. Keep year-level output so that
the accelerated calculation can be compared directly with step_numeric.
"""
from collections import namedtuple
from functools import lru_cache
import json

import numpy as np
import pandas as pd
from numba import njit, prange

from e5_robust_priorities import SM, OUT, model, frozen, throughput, patched_init
from src.v3_annual_calibrated import expectation_packet, forecast_level

Settings = namedtuple("Settings", """
    state shares growth generation_trend service budget industry reference biomass costs
    lag retirement initial net delta variable cap prices intensity anchor cap0 domestic production base_storage
    direct utilisation utilisation_gain cost_response shortage_response adjustment acceptance
    storage_gain release recharge reserve feedback no_thermal scarcity drift gain maximum sink
""")
TWH = model.TWH_PER_MTCE
YEARS = 46
METRICS = ("power_twh", "direct_mtce", "spend_tn", "net_mt", "carbon_price", "coal_twh",
           "gas_twh", "wind_gw", "solar_gw", "firm_gw", "curtailed_twh",
           "coal_short_mtce", "oil_short_mtce", "gas_short_mtce", "coal_gw", "gas_gw")
LAGS = pd.read_csv(OUT/"e7_choices.csv").query("scenario=='policy'").set_index("cell").representative


@lru_cache(maxsize=1)
def inputs():
    data = model.load_data(SM)
    protocol = json.loads((SM/"config/v6_annual_experiments.json").read_text(encoding="utf8"))
    params = model.calibrate(data, protocol["calibration_end"])
    bench = json.loads((SM/"data/benchmarks_2025.json").read_text(encoding="utf8"))
    _, _, k, *_ = frozen._observations(data, 2024)
    u = throughput(k, "native", bench)
    return data, params, bench, u, throughput(k, "observed 2025", bench)-u


@lru_cache(maxsize=1)
def settings():
    data, params, bench, _, delta = inputs()
    x, p = patched_init("observed 2025", ("pipeline",), bench)(data, params)
    s = model._decision_scenario(data, {"name": "policy"})
    assert not s["annual_shock_years"] and s["supply_multiplier"] == s["import_multiplier"] == 1.
    x[212] = s["carbon_price_start_cny_t"]
    e, anchor = p["engineering"], p["investment_reference"]
    gdp = p["base_gdp"]
    t = np.arange(1, YEARS+1)
    shares = np.array([expectation_packet(p, s, y)[2] for y in range(2024, 2025+YEARS)])
    service = np.array([expectation_packet(p, s, y)[0] for y in range(2025, 2025+YEARS)])
    ratios = []
    for year in range(2025, 2025+YEARS):
        y = p["gdp_history"].get(str(year), gdp*(1+s["gdp_growth"][0 if year<=2030 else 1 if year<=2040 else 2]))
        ratios.append(y/gdp)
        gdp = y
    gen_trend = np.array([forecast_level(1., r, 1, p["expectations"]["electricity_fit"]) for r in ratios])
    costs = np.tile(np.asarray(e["capital_cost_million_cny"], float), (YEARS, 1))
    costs[:, 4:8] *= np.exp(-s["cost_decline_per_year"]*t[:, None])
    emission = np.array(p["emission_factors"])
    intensity = np.array([emission[0]/(.4*TWH), emission[2]/(.55*TWH), 0, 0, 0, 0, 0])
    variable = np.array([300., 600., 20., 15., 5., 5., 250.])
    cap0 = np.asarray(anchor["capital_cost_million_cny_per_gw"], float)
    profit0 = 8.76*np.array(anchor["utilisation"])*(
        anchor["market_price_cny_mwh"]-variable-anchor["carbon_price_cny_t"]*intensity)-.08*cap0
    retirement = np.asarray(e["retirement_fraction"])
    util = np.tile(np.asarray(p["utilisation"]), (YEARS, 1))
    util[0, 6] = x[210]
    util[1:, 6] = e.get("biomass_utilisation_nea2024", 208.3/(45.99*8.76))
    return Settings(
        x, shares, np.asarray(ratios), gen_trend, service,
        p["base_budget"]*(service/p["initial_service"])**.7*s["annual_budget_multiplier"],
        p["base_industry"]*(service/p["initial_service"])*np.exp(-.01*t),
        p["base_national_co2"]*np.exp(-s["carbon_reference_decline_per_year"]*np.maximum(t-6, 0)),
        p["initial_biomass_generation_twh"]*np.exp(s["biomass_feedstock_growth_per_year"]*np.arange(1, YEARS+16)),
        costs, np.ceil(LAGS.to_numpy()[:, None]*e["construction_years"]).astype(np.int64), retirement,
        np.array(p["reference_capacity0"]), np.array(p["reference_net_increment"]), delta, variable,
        np.array([.15,.20,.15,.08,.40,.50,.20,.50,.15,.15,.10,.20]), emission, intensity, profit0, cap0,
        np.array(p["domestic_retention_fraction"]), np.expm1(p["production_growth"])+retirement[9:], np.array(p["base_orders"][7:9]),
        np.array(e["direct_use_efficiency"]), util, p["expectations"]["utilisation_response"],
        e["cost_response"], e["shortage_response"], e["share_partial_adjustment"],
        e["annual_vre_acceptance_base"], e["annual_vre_acceptance_storage_gain"],
        e["max_stock_release_fraction_per_year"], e["max_recharge_fraction_of_demand"],
        e["reserve_days"]*s["reserve_multiplier"]/365., e["investment_feedback"],
        e["no_thermal_market_price_cny_mwh"], e["market_scarcity_price_cny_mwh"],
        s["carbon_price_drift_cny_t"], e["carbon_feedback_gain_cny_t"],
        e["carbon_price_max_cny_t"], e["sink_mt"])


@njit(cache=True)
def annual(p, scenario, priorities, end):
    """Input rows are (delay cell, wind, solar, smooth share) and annual priorities."""
    cell, wind, solar, mixing = scenario
    delays = p.lag[int(cell)]
    net = p.net.copy()
    net[4] += p.delta[0]*wind
    net[5] += p.delta[1]*solar
    shares = p.state[1:5].copy()
    assets = p.state[5:17].copy()
    stocks = p.state[17:20].copy()
    imports = p.state[213:216].copy()
    queue = np.zeros((YEARS+15, 12))
    queue[:15, :] = p.state[20:200].reshape(12, 15).T
    price = p.state[212]
    shortage = p.state[200:204].copy()
    generation = p.state[204:211]*assets[:7]*8.76
    record = np.empty((end, len(METRICS)))
    for i in range(end):
        # The policy case features 2% annual cost decline against a 1.5% reference.
        target = np.empty(4)
        adjusted = np.empty(4)
        for j in range(4):
            change = ((price-100.-3.*i)*p.prices[j]/2000. if j < 3
                      else .6*(np.exp(-.005*(i+1))-1.))
            target[j] = np.log(p.shares[i+1, j])-p.cost_response*change-p.shortage_response*shortage[j]
            adjusted[j] = p.shares[i+1, j]*shares[j]/p.shares[i, j]
        target = np.exp(target-target.max())
        shares = (1-p.adjustment)*adjusted/adjusted.sum()+p.adjustment*target/target.sum()
        direct = p.service[i]*shares[:3]/p.direct[:3]/TWH
        demand = p.service[i]*shares[3]/p.direct[3]
        old = assets
        assets = old-old*p.retirement+queue[i]
        potential = assets[:7]*p.utilisation[i]*8.76
        potential[6] = min(potential[6], p.biomass[i])
        limit = min(.95, p.acceptance+p.storage_gain*(assets[7]+assets[8])/max(demand/5., 1.))
        vre = potential[4]+potential[5]
        expected = generation*p.generation_trend[i]
        generation = potential.copy()
        generation[:2] = 0.
        generation[4:6] *= min(vre, demand*limit)/vre
        if generation.sum() > demand:
            generation *= demand/generation.sum()
        thermal = max(demand-generation.sum(), 0.)
        operating = (300.+price*.82, 600.+price*.37)
        first = 0 if operating[0] <= operating[1] else 1
        generation[first] = min(thermal, potential[first])
        generation[1-first] = min(thermal-generation[first], potential[1-first])

        requested = direct.copy()
        requested[0] += generation[0]/(.4*TWH)
        requested[2] += generation[1]/(.55*TWH)
        imports *= max(p.growth[i], 1.)
        ordinary = assets[9:]*p.domestic+imports
        release = np.minimum(stocks*p.release, np.maximum(requested-ordinary, 0.))
        ratio = np.minimum(requested, ordinary+release)/requested
        recharge = np.minimum(np.maximum(requested*p.reserve-(stocks-release), 0.), requested*p.recharge)
        stocks += np.minimum(recharge, np.maximum(ordinary-requested, 0.))-release
        generation[0] *= ratio[0]
        generation[1] *= ratio[2]
        lost = max(demand-generation.sum(), 0.)
        curtail = (potential[2:]-generation[2:]).sum()
        total = (requested*ratio*p.prices).sum()+p.industry[i]
        record[i, 0] = lost
        record[i, 1] = (direct-direct*ratio).sum()
        record[i, 3] = total-p.sink
        record[i, 4] = price
        record[i, 5:7] = generation[:2]
        record[i, 7:9] = assets[4:6]
        record[i, 9] = assets[2]+assets[3]+assets[6]
        record[i, 10] = curtail
        record[i, 11:14] = direct-direct*ratio
        record[i, 14:16] = assets[:2]

        active0, active1 = generation[0] > 1e-6, generation[1] > 1e-6
        marginal = max(operating) if active0 and active1 else (
            operating[0] if active0 else (operating[1] if active1 else p.no_thermal))
        f = lost/demand
        smooth = marginal+max(p.scarcity-marginal, 0.)*f/(f+.01)
        market = (1-mixing)*(p.scarcity if lost > 1e-6 else marginal)+mixing*smooth

        # New projects compete under the same funding and build-rate limits.
        stress = f+shortage[3]
        shortage[:3] = 1.-ratio
        shortage[3] = f
        wanted = np.empty(12)
        price_tag = 0.
        for j in range(12):
            relative = 1.
            if j < 7:
                h = i+1+delays[j]
                base = max(0., p.initial[j]+net[j]*h-(1.-p.retirement[j])*(p.initial[j]+net[j]*(h-1)))
                profit = generation[j]*(market-p.variable[j]-price*p.intensity[j])-.08*p.costs[i, j]*assets[j]
                signal = (profit-assets[j]*p.anchor[j])/max(.08*p.cap0[j]*assets[j], 1.)
                relative = min(2., max(0., 1.+.25*signal))
                feedback = p.utilisation_gain*(generation[j]-expected[j])/8.76+p.feedback*assets[j]*stress
                if j == 4 or j == 5:
                    feedback -= p.feedback*assets[j]*curtail/max(vre, 1.)
            elif j < 9:
                base = p.base_storage[j-7]
                feedback = p.feedback*(curtail+lost)/(4.*.365)/20.*(1. if j == 7 else .15)
            else:
                base = assets[j]*p.production[j-9]
                feedback = p.feedback*assets[j]*shortage[j-9]
            order = max(base+feedback, 0.)*relative*priorities[i, j]
            if j == 6:
                future = p.biomass[i+delays[j]]/(p.utilisation[i, j]*8.76)
                order = min(order, max(0., future-assets[j]-queue[i+1:i+16, j].sum()))
            wanted[j] = min(order, max(old[j]*p.cap[j], 1.5*base))
            price_tag += wanted[j]*p.costs[i, j]
        factor = min(1., p.budget[i]/max(price_tag, 1e-12))
        record[i, 2] = price_tag*factor/1e6
        for j in range(12):
            queue[i+delays[j], j] += wanted[j]*factor
        price = min(p.maximum, max(0., price+p.drift+p.gain*(total/p.reference[i]-1.)))
    return record


@njit(parallel=True, cache=True)
def batch(p, cases, rules, end=36):
    """Broadcast a single policy across scenarios, or one scenario across policies."""
    assert len(cases) == len(rules) or min(len(cases), len(rules)) == 1
    n = max(len(cases), len(rules))
    totals = np.empty((n, 4))
    for k in prange(n):
        path = annual(p, cases[k % len(cases)], rules[k % len(rules)], end)
        for j in range(4):
            totals[k, j] = path[:, j].sum()
    return totals


def priority(choice, late=None, switch=2041):
    def vector(a):
        v, d, s, f, c, g = a
        return [c, g, d, d, v, v, d, s, s, f, f, f]
    order = np.tile(np.asarray(vector(choice), float), (YEARS, 1))
    if late is not None:
        order[switch-2025:] = vector(late)
    return order


def original(scenario, priorities, end=36):
    """Drive the unmodified annual step with the same policy and annual inputs."""
    data, params, bench, prior, delta = inputs()
    cell, w, v, mix = scenario
    x, p = patched_init("observed 2025", ("pipeline",), bench)(data, params)
    p["reference_net_increment"][4:6] = list(prior+delta*np.array([w, v]))
    s = model._decision_scenario(data, {"name": "policy", "construction_delay_multiplier": LAGS.at[int(cell)]})
    x[212] = s["carbon_price_start_cny_t"]
    rows = []
    for i in range(end):
        s["investment_priority"] = priorities[i]
        x, m = model.step_numeric(x, p, s, 2025+i, settings().growth[i], {"market_price_rule": float(mix)})
        rows.append([m[2], (m[21:24]-m[24:27]).sum(), m[8]/1e6, m[5], m[12], m[14], m[15],
                     x[9], x[10], x[7]+x[8]+x[11], m[7], *(m[21:24]-m[24:27]), x[5], x[6]])
    return np.asarray(rows)


if __name__ == "__main__":
    from e15_repair import REPAIR
    fixed = priority(REPAIR)
    table = pd.read_csv(OUT/"e15_panel.csv")
    cases = table[["cell", "wind_persistence", "solar_persistence", "price"]].to_numpy().copy(order="C")
    delta = batch(settings(), cases, fixed[None])-batch(settings(), cases, np.ones_like(fixed[None]))
    expected = table[["power_shortage", "fuel_shortage", "spending_tn", "cumulative_net_mt"]].to_numpy()
    print("Max absolute deviation from the archived differences", np.abs(delta-expected).max(axis=0))
    np.testing.assert_allclose(delta, expected, atol=1e-7, rtol=0)
