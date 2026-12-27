# Investment priorities when construction times are uncertain

The same installed capacity can support several expectations about future orders. Can one set of priorities reduce cumulative emissions without increasing electricity shortages, direct fuel shortages or investment? Among 1,566 choices in the policy scenario, a 25% construction delay limit permits a worst-case saving of **1,479.94 Mt of CO₂**. Extending the limit to 50% changes the preferred priority for gas generation. Beyond that threshold no choice in this menu meets the full set of requirements.

[Annual simulator](support_material/src/v6_annual.py) · [Delay regimes](results/extension/e7_choices.csv) · [Common policy](results/extension/e9_bounds.csv) · [Longer construction times](results/extension/e11_priorities.csv)

All numbers refer to the competition simulator. They are comparisons with the original unit priorities **at the same inputs**, accumulated over 2025–2060. The model need not describe how real investment, demand or dispatch would respond. The percentage limits are specific to the action set, the delay mechanism and the finite grid of expectations.

[Further study](timing.md) separates technologies and allows priorities to change over time. The design now covers all eleven construction classes and constrains cumulative outcomes at each year-end.

## 1. Separate installed capacity from expected construction

Set the initial queue for wind and solar so that all runs start with the observed 2025 capacities of 640.01 and 1,201.73 GW respectively. The queue and the growth assumptions used in new orders can differ. Write $g^0$ for mean annual net additions over 2022–2024 and $g^1$ for the 2025 additions. Investors' reference increments are

$$
g_j=g_j^0+\lambda_j(g_j^1-g_j^0),\qquad 0\le\lambda_j\le1,\quad j\in\{\text{wind},\text{solar}\}.
$$

Thus the exercise conditions on 2025 information. It does not predict the already observed fleet. A priority vector multiplies desired orders before physical caps and pro-rata budget scaling. Its six entries, in the order used throughout the tables, are wind and solar, nuclear/hydro/biomass, storage, direct fuel supply, coal generation and gas generation. A multiplier of two is a weight on desired orders. It does not imply twice the installed capacity.

**E5. Why distinguish power and direct fuels?** On the eight corners of two scenarios and two expectation levels per technology at normal construction speed, compare 48 vectors by the largest within-corner, range-normalised regret over cumulative emissions and unserved useful service. The winner doubles the second weight. Testing two scenarios, five levels per technology and three delay multipliers gives 150 cases. All reduce carbon, while 147 increase unmet useful service.

A second menu of 150 vectors screens out increases in total unmet service at the original corners. Its winner also raises the fuel-supply priority to 1.25. Total unmet service rises in 17 of the 150 cases, yet electricity shortfalls rise in **121**. A reduction in direct fuel shortfalls can hide the loss of electricity. [Design](extension/e5_robust_priorities.py) · [Initial comparisons](results/extension/e5_changes.csv) · [Combined-service comparison](results/extension/e5_service_policy.csv)

**E6. Three separate constraints.** For a case $s$, let $\Delta$ denote a change versus unit priorities. Choose one action $a$ on a specified set $S$ by solving

$$
\min_a\max_{s\in S}\Delta C_{as}
\quad\text{subject to}\quad
\Delta P_{as}\le0,\quad\Delta F_{as}\le0,\quad\Delta I_{as}\le0\quad(s\in S).
$$

Here $C$ is net CO₂ in Mt, $P$ is unmet electricity in TWh, $F$ is unmet direct fuel in Mtce and $I$ is investment in trillion CNY. Numerical tolerances are respectively $10^{-6},10^{-6},10^{-8}$ for the three constraints. These are cumulative requirements. The simulator separately enforces every annual budget. E6–E8 break ties by average carbon change, then by the priority vector. E6 evaluates [294 vectors](extension/e6_supply_floors.py) at four corners, two scenarios and delay multipliers 1, 1.5 and 2, giving 7,056 cases. A common decision over all 24 inputs selects the reference. Allowing separate choices changes only the policy scenario at normal construction speed. [Differences](results/extension/e6_differences.csv)

## 2. A continuous interval has eleven exact construction regimes

Both the expectation of future supply and actual queue insertion use a whole number of years. The native construction periods are $(2,2,5,4,2,1,2,1,4,2,3,2)$. A multiplier $d$ enters only through $\lceil k_j d\rceil$. Sort the distinct fractions $i/k_j$ for $k_j\le i\le2k_j$. Each resulting interval is open on the left and closed on the right, with $\{1\}$ as its own case. Throughout one such interval all the simulator's construction periods, and hence all trajectories at fixed other inputs, coincide. The [enumerator](extension/e7_lag_cells.py) uses rational breakpoints and checks each representative.

**E7.** Compare 294 vectors over both scenarios, the eleven regimes and the four wind/solar corners. The [25,872 differences](results/extension/e7_design.csv) reuse the three E6 regimes. With these weights, only the first three policy regimes yield a strict reduction at every corner. Of 21 other expectations per regime on a 5-by-5 grid, the third choice raises unmet fuel at six. [Other expectations](results/extension/e7_interior.csv)

**E8.** Require one action to span all delays through 25%. Only one of the 294 vectors meets all three constraints and strictly improves carbon at all twelve design points. Its smallest reduction there is 148.47 Mt. Evaluate this shared rule, the regime-specific rules and the no-delay choice on all 289 pairs of expectations spaced by 1/16 per regime. The third regime illustrates the tension.

| Choice for $1.2<d\le1.25$ | Cases raising a shortage or spending | Cases without carbon reduction | Largest carbon change, Mt |
|---|---:|---:|---:|
| Reuse no-delay choice | 288 | 0 | −6,067.23 |
| Regime-specific corner choice | 76 | 0 | −934.24 |
| One choice from the twelve corners | 0 | 10 | +91.23 |

The first 25 points had been inspected in E7. The [split table](results/extension/e8_summary.csv) separates the remaining 264 inputs, where the regime-specific choice raises the direct fuel shortfall 70 times. The grid is a numerical design. These counts have no probability interpretation. [Code](extension/e8_delay_insurance.py) · [All three rules](results/extension/e8_grid.csv)

## 3. Search for a single robust decision

**E9.** Retain the previous 294 actions. Around the promising region vary the wind/solar and direct-fuel weights independently from 1 to 1.5 in steps of 1/16 and coal and gas generation from 1 to 1.75 in steps of 1/4. Fix nuclear/hydro/biomass at 2 and storage at 1 in this additional grid. The union contains 1,566 actions. This refinement was motivated by E8.

For each action keep a lower bound on its worst carbon change, obtained by testing only some scenarios. A violation of any supply or spending constraint eliminates it. So does a nonnegative carbon change for a non-reference action, since unit priorities achieve zero. Initialise with the twelve corners and two difficult E8 scenarios. Choose the least lower bound, resolving ties lexicographically, and simulate that action on the full 867 cases. Add the most adverse point of each objective and constraint to the active scenarios. Repeat until a feasible candidate's full maximum equals the best lower bound.

Only 20 distinct scenarios enter the final comparison of remaining actions. This requires **5,171 simulator calls**, including evaluations of the reference, through termination. The full product would be 1,357,722 action–scenario combinations. Every excluded vector has a witness that it violates a constraint or cannot improve on the attained maximum. Together with the full winning panel this certifies the finite minimax decision up to simulator precision. A second grid shifts each axis to its sixteen interval midpoints without changing the selected rule.

| Delay multiplier | Worst net CO₂ change, 289 inputs (Mt) | Mean change (Mt) | Worst change at 256 midpoints (Mt) |
|---|---:|---:|---:|
| 1 | −5,328.24 | −5,553.55 | −5,376.58 |
| (1, 1.2] | −1,681.62 | −2,227.98 | −1,694.62 |
| (1.2, 1.25] | −1,479.94 | −1,954.41 | −1,480.00 |

The winner **(1.125, 2, 1, 1.25, 1.5, 1.5)** meets the three conditions at all 867 design points and 768 midpoints. The limiting design point has wind weight $\lambda_w=0$ and solar weight $\lambda_s=11/16$ in the third delay regime. It would be missed by checking corners alone. [Algorithm](extension/e9_scenario_cuts.py) · [Iteration bounds](results/extension/e9_bounds.csv) · [One witness per action](results/extension/e9_witnesses.csv) · [Full panels](results/extension/e9_panels.csv) · [Midpoints](results/extension/e9_midpoints.csv)

## 4. The price of a longer guarantee

**E10.** Extending the 25% action just into the next regime produces a counterexample at $(\lambda_w,\lambda_s)=(0,1)$. The action still cuts emissions by 1,912.51 Mt but adds 43.90 TWh of unmet electricity. This case motivates changing the priority vector with the required horizon.

Of 1,566 vectors, 41 have an E9 witness that meets all constraints and has negative carbon change. This is a necessary condition for strict improvement on the full domain. The [extension search](extension/e10_breakpoint.py) first challenges these 41 on the next delay regime and then checks the original regimes and later ones. Thirty fail in $(1.25,4/3]$, six more in $(1.4,1.5]$, and the final five fail in $(1.5,1.6]$. The [41 explicit exclusions](results/extension/e10_exclusions.csv) and E9 table together exhibit at least one failure per action when the upper multiplier exceeds 1.5. The failure point within a regime need only be tested once, since the entire regime has the same integer construction periods.

**E11.** All five survivors through 1.5 are assessed again over all six regimes and 289 reference pairs. The [full panel](results/extension/e11_grid.csv) has 8,670 rows. Each of the five covers the 1,734 conditions. The best worst-case reduction is **449.88 Mt** with **(1.125, 2, 1, 1.25, 1.5, 1.25)**. It occurs at $(1,13/16)$ in the last regime. All 1,536 [additional midpoints](results/extension/e11_midpoints.csv) meet the constraints and the smallest reduction is 467.29 Mt. The midpoints in the first three regimes had already informed the study of a different decision. [All five choices](results/extension/e11_priorities.csv) · [Script](extension/e11_longer_horizon.py)

The two winners differ only in the priority on gas-fired generation, which falls from 1.50 to 1.25. At the counterexample above, this restores the electricity constraint, moving the change from +43.90 to −73.64 TWh. The corresponding carbon reduction falls from 1,912.51 to 945.32 Mt. This is a controlled comparison of two actions in the simulator. The gain in protection is purchased with a smaller reduction in this case.

![Changes in cumulative emissions under the two construction guarantees](../reanalysis/figures/construction.png)

**Interpretation.** The construction partition exhausts a continuous delay interval under the stated rounding rule. The wind and solar experiments cover finite grids only. The 50% limit is a result about common, fixed priority vectors within the tested menu. Year-dependent investment rules, other multipliers and different models may have other limits.

## What if the power market responds differently to shortages?

**E12.** Scarcity prices alter revenue and hence future investment. In the original rule the price jumps to a scarcity tier $h$ once annual unmet electricity exceeds $10^{-6}$ TWh. In the alternative rule the premium above marginal cost $m$ grows continuously with the unmet fraction $f$,

$$p=m+\max(h-m,0)\frac{f}{f+0.01}.$$

A 1% unmet fraction gives half the premium. This is a choice of model for a sensitivity experiment. Both the proposed action and the unit-weight reference face the same price mechanism within each pair.

The first rule has already eliminated 1,561 of the 1,566 actions through the 50% delay horizon. Evaluate the five survivors again under the smooth rule. The E11 winner violates a supply constraint in 152 of 1,734 cases. In the last construction regime at $(13/16,13/16)$ it adds 72.27 TWh of electricity shortage and 34.64 Mtce of direct-fuel shortage. One common choice remains, with gas priority 1. Its smallest reduction is 149.80 Mt under the step rule and 1,570.80 Mt under the smooth rule. [Price experiment](extension/e12_price_rule.py) · [Smooth-price cases](results/extension/e12_smooth.csv) · [Five choices](results/extension/e12_summary.csv) · [Common decision](results/extension/e12_common.csv)

**E13.** The change from 1 to 1.25 in gas priority is large enough to conceal an intermediate decision. Hold the firm generation and storage weights at 2 and 1. Search wind/solar in $[1,1.25]$ and direct fuels in $[1.125,1.375]$ at intervals of $1/32$, coal in $[1.25,1.75]$ at intervals of $1/8$ and gas in $[0.875,1.25]$ at intervals of $1/16$. These 2,835 choices form a second, exploratory menu informed by the first search.

| Priority on gas, all other weights as in E11 | Minimum saving, step (Mt CO₂) | Minimum saving, smooth (Mt CO₂) | Cases violating a constraint across both rules |
|---:|---:|---:|---:|
| 1 | 149.80 | 1,570.80 | 0 |
| **1.0625** | **212.60** | **1,652.02** | **0** |
| 1.25 | 449.88 | 1,864.75 | 152 |

The best common decision is **(1.125, 2, 1, 1.25, 1.5, 1.0625)**. The change in gas priority alone lifts the minimum saving by 41.9% relative to the first common choice. The smallest saving occurs with step pricing at $(1,13/16)$ in the last construction regime. Across 3,072 additional cases at the centres of the expectation cells, no constraint is breached and the smallest savings are 227.82 Mt under step pricing and 1,665.68 Mt under smooth pricing. Some of these expectation pairs informed previous studies of other decisions.

**Why five detailed comparisons suffice.** Minimise the largest change in emissions. A single case either excludes a choice by a constraint violation or gives a lower bound on its maximum change. The search repeatedly evaluates the choice with the smallest surviving bound and shares each new limiting case with the other choices. The full maximum for the fifth challenger equals its lower bound, −212.595340 Mt. Every other choice has a recorded violation or a bound at least this large. This proves optimality for this menu on the 3,468 cases. Since the best common choice on the first menu is weaker, the result holds on their union. The study covers two price rules and finite expectation grids. It does not optimise over all real-valued weights or infer the true price response.

[Search](extension/e13_two_prices.py) · [One case per choice](results/extension/e13_witnesses.csv) · [Five challengers](results/extension/e13_bounds.csv) · [Winning decision](results/extension/e13_panel.csv) · [Midpoints](results/extension/e13_midpoints.csv)

## 5. Can an intermediate price be harder than both endpoints?

**E14.** For every simulated year and each plan's own state, form a market price

$$
p_\alpha=(1-\alpha)p_{\rm step}+\alpha p_{\rm smooth}.
$$

Keep $\alpha$ constant through the trajectory. The two prices are computed **within the annual update**, so this intervention changes revenues, orders, later supply and carbon feedback. Interpolating the final outputs of two experiments would miss these responses. Evaluate the E13 policy at nine shares from 0 to 1 in steps of 1/8. Each share has six delay regimes and 289 pairs of wind and solar persistence. The E13 endpoint results are reused.

The policy fails in **one of the 15,606 cells**. At the 50% delay limit, with persistence $(10/16,14/16)$ and a smooth share of 7/8, the electricity shortfall rises by 3.1223 TWh. This is a violation even though the paired model also lowers direct-fuel shortfall by 97.09 Mtce and cuts cumulative net emissions by 2,177.58 Mt. A saving in one service cannot offset a breach in the other.

[E14 model](extension/e14_blend.py) · [All cases](results/extension/e14_blend_panel.csv) · [Nine price rules](results/extension/e14_blend_summary.csv)

**E15.** Add fifteen gas priorities $257/256,\ldots,271/256$ with the other five coordinates at the E13 choice. Keep all 2,835 previous actions. This exploratory refinement was motivated by the newly identified constraint. The strongest minimum saving among the 2,850 choices is **124.4512 Mt** at $(1.125,2,1,1.25,1.5,269/256)$. All 15,606 simulated cases pass the supply and spending limits, using the E9 tolerances of $10^{-6}$ in each shortfall and $10^{-8}$ trillion CNY in expenditure. The limiting emissions case uses a smooth share of 1/8 and persistence $(14/16,7/16)$ in delay regime 5.

| Gas priority | Change in electricity shortage at the E14 failure (TWh) |
|---:|---:|
| 269/256 | −0.87882 |
| 270/256 | +0.46967 |
| 271/256 | +1.80961 |
| 272/256 (E13) | +3.12226 |

For each rival, a single case where it breaks a constraint or reduces emissions by less than 124.4512 Mt proves that it cannot improve the minimum. Existing adverse cases remain valid because the new grid includes both endpoints. For the remaining choices evaluate the newly binding electricity or carbon cases and a smooth-price case at $(12/16,15/16)$. The winning action alone needs a complete grid for this comparison.

[Search and full-grid evaluation](extension/e15_repair.py) · [New comparison rows](results/extension/e15_cuts.csv) · [One witness per choice](results/extension/e15_witnesses.csv) · [Winning action](results/extension/e15_panel.csv)

## 6. A change in the order of coal and gas generation

![Coal and gas switch order at different smooth shares, changing paired cumulative savings](../reanalysis/figures/merit_order.png)

**E16.** Why does the smallest carbon saving occur between the price endpoints? The dispatch costs in CNY per MWh for coal and gas are respectively $300+0.82c$ and $600+0.37c$, where $c$ is the model's carbon price in CNY per tonne. Their order switches at

$$
c^*=\frac{600-300}{0.82-0.37}=666.\overline{6}.
$$

At delay 1.5 and persistence $(14/16,7/16)$, inspect the 2053 dispatch for 65 shares from zero to 1/4. Bisect the adjacent grid intervals that straddle the threshold 20 times. The reference reaches the switch at approximately 10.5712% smooth pricing. The E13 and E15 policies reach it at 16.6496% and 18.0224%, respectively. Within a bracket the two sides differ in share by less than $4\times10^{-9}$.

* The **reference** switches first. Its gas generation in 2053 rises from zero to 1,143.28 TWh, while coal generation falls by almost the same amount. Net emissions that year fall by 531.76 Mt. Relative cumulative savings from E15 consequently fall from 637.18 to **84.63 Mt**, despite almost no change in the E15 trajectory itself.
* The **E15 policy** switches later. Its gas generation rises from zero to 977.78 TWh, and cumulative savings recover from 233.69 to 692.43 Mt across that bracket.

The interval in which the reference has switched and the new policy has not is particularly unfavourable to the policy. This is a mechanism in the competition simulator. The 84.63 Mt observation lies outside the nine-price grid and is below the grid minimum. The finite-grid optimum does not bound the whole continuum of scarcity rules. The slice was chosen after inspecting the grid.

[Annual calculation](extension/e16_merit_order.py) · [65 weights and three policies](results/extension/e16_slice.csv) · [Threshold brackets and paired outcomes](results/extension/e16_thresholds.csv)

## Commands

From this directory use Python 3.13.5 and the scientific packages in [requirements.txt](support_material/requirements.txt). No new data are required. Keep the order below because later stages reuse earlier tables. E7–E16 perform many annual simulations.

```sh
python -m pip install -r support_material/requirements.txt
python extension/e5_robust_priorities.py
python extension/e6_supply_floors.py
python extension/e7_lag_cells.py
python extension/e8_delay_insurance.py
python extension/e9_scenario_cuts.py
python extension/e10_breakpoint.py
python extension/e11_longer_horizon.py
python extension/e12_price_rule.py
python extension/e13_two_prices.py
python extension/e14_blend.py
python extension/e15_repair.py
python extension/e16_merit_order.py
```
