# When should the investment rule change?

The earlier [six-priority analysis](priorities.md) found that a construction multiplier of 1.5 marked the end of a feasible range for a particular menu. The same boundary now has a different role. It tells the planner **when to begin a two-year transition**. With the new rule, the original supply and spending requirements can be met through twice the normal construction time in the simulator. The rule also controls cumulative emissions and supply at intermediate dates.

## 1. What is being compared?

The reference has unit investment priorities. We match it at the same construction times, wind and solar extrapolations, scarcity pricing and observed initial pipeline. A priority multiplies desired orders before the annual build limit, feedstock limit and joint investment budget. A coefficient of two does not double installed capacity. Construction delay changes the year in which a decision affects the fleet.

The original annual model applies a ceiling to each technology's lead time. Scaling the leads by any factor from 1 through 2 gives exactly [eleven distinct delay classes](results/extension/e7_choices.csv). The renewable extrapolations each take 17 levels from 0 to 1. The smooth share in the scarcity price takes nine levels. This gives **28,611 scenarios**. The objective is the smallest 2025–2060 net CO₂ saving over these scenarios. The constraints are cumulative electricity shortfall, direct fuel shortfall and spending no greater than the reference. For positive delay we also require at least 1% lower cumulative electricity and direct fuel shortfalls by the endpoint. A shortfall is summed across years in TWh or Mtce. Direct fuel covers the sum for coal, oil and gas.

The design is exploratory. We used earlier simulations and numerical searches over technology priorities to choose two rounded sets of levels, then solved the indicated finite problems. The independent scenario draws below probe interpolation. There is no claim of optimality over all real-valued priorities or all continuously varying scenarios.

## 2. Is it the investment mix or its timing?

E18 gives each of eight technologies two possible priority levels. The levels in the first and second columns below are the endpoints of the search. Wind is fixed at 0.25 for this comparison. Biomass and the two storage technologies stay at 1. There are $2^8$ choices for the first 16 years and $2^8$ for the following 20 years. Compare each two-phase policy $(a,b)$ with its fixed counterpart $(16a+20b)/36$. The two menus each have **65,536** policies. The matching holds for average priorities, with realised spending determined inside the model.

| Technology | Level A | Level B | Best fixed | 2025–2040 | 2041–2060 | Opening rule in E20 |
|---|---:|---:|---:|---:|---:|---:|
| Coal power | 0.75 | 0.25 | 0.75 | 0.75 | 0.25 | 0.80 |
| Gas power | 1 | 3.5 | 3.5 | 1 | 3.5 | 0.60 |
| Nuclear | 1 | 1.25 | 1 | 1 | 1.25 | 0.25 |
| Hydro | 1.25 | 3.75 | 1.25 | 1.25 | 3.75 | 1.75 |
| Wind | 0.25 | 0.25 | 0.25 | 0.25 | 0.25 | 0.75 |
| Solar | 2 | 0.675 | 2 | 2 | 0.675 | 2.25 |
| Coal production | 0.25 | 0.375 | 0.25 | 0.25 | 0.25 | 0.25 |
| Oil production | 0.25 | 0.5 | 0.25 | 0.25 | 0.25 | 0.25 |
| Gas production | 3.5 | 0.9 | 3.5 | 3.5 | 0.9 | 1.75 |

The fixed winner saves at least **3,337.99 Mt** on the design grid. The two-phase winner saves at least **13,722.83 Mt**. For a proposed winner a full scan gives a feasible value. A single scenario for each rival suffices if it violates a constraint or its saving is no larger than the winner's minimum. Screening first at the 88 corners leaves 864 fixed and 721 two-phase policies. One full scan per family plus a further scenario for the other policies settles the comparison to numerical tolerance. A subsequent scan of the tied candidates finds three fixed winners (IDs 16448, 16449 and 16704) with identical four-outcome arrays on this grid. They differ only in gas production priority. The results below use the lowest ID. The two-phase winner is ID 249.

[E18 program](extension/e18_timing.py) · [Selected priorities](results/extension/e18_policies.json) · [Grid and reference](results/extension/e18_grid.csv) · [Fixed witnesses](results/extension/e18_constant.npz) · [Two-phase witnesses](results/extension/e18_staged.npz)

### A new set of 180,224 scenarios

E19 evaluates 16,384 scrambled Sobol points per delay class. Each point gives the wind extrapolation, solar extrapolation and smooth share. The same points are used in all classes. The rows below report observed minima and numbers of scenarios. A failure in the middle column means higher electricity shortage, fuel shortage or spending. The last column also counts misses of the new 1% margin. Positive savings indicate lower emissions.

| Policy through 2060 | Minimum saving (Mt) | Supply or spending failures | Including margin misses |
|---|---:|---:|---:|
| Best matched fixed rule | 3,349.39 | 0 | 0 |
| Best two-phase rule | 13,715.70 | 0 | 0 |
| Separately tuned fixed rule outside the menu | 6,822.96 | 0 | 1 |
| Fixed mean of the two-phase winner | 7,657.16 | 163,840 | 163,840 |
| Same two blocks in reverse order | 23,547.76 | 180,224 | 180,224 |
| Earlier E15 rule over the enlarged domain | −1,644.63 | 1 | 10 |

The fixed comparator outside the matched menu illustrates the importance of the chosen levels. Reversing the two blocks gives the largest minimum saving in this table but also raises shortages. Its extra reduction cannot be interpreted as a clean gain in service efficiency. The mean and reversed policies keep the same time average of priorities as the two-phase winner. Their differences arise from the timing of orders and subsequent market, capacity and demand responses.

![Matched timing experiment and number of violations](../reanalysis/figures/energy_timing.png)

[E19 program and seed](extension/e19_challenge.py) · [Results by delay](results/extension/e19_challenge.csv) · [Extreme scenarios](results/extension/e19_extremes.csv) · [Annual trajectories at the extrema](results/extension/e19_paths.csv)

## 3. Can the transition avoid an early emissions increase?

For $q$ equal to electricity shortfall, direct fuel shortfall, investment or net emissions, require

$$
D_{q,t}=\sum_{h=2025}^t(q_h^{\rm policy}-q_h^{\rm reference})\le 0
\quad\text{for each } t=2025,\ldots,2060.
$$

A lower shortfall in 2030 can offset a higher shortfall in 2031. A gain in 2060 cannot excuse a deficit in 2030. The two-phase winner meets the terminal requirements. It nevertheless increases cumulative net emissions at some earlier date in 5,063 design scenarios, reaching a maximum increase of 79.45 Mt.

E20 allows two special opening years, then follows the two-phase winner on its original calendar. Seven technologies have three opening levels each, giving 2,187 opening vectors. The new rule uses one piece of information known at approval, the construction class. No future fuel shortage, electricity price or future emissions enter the rule.

* **Classes 0–5** have multiplier at most 1.5. Use the opening column in 2025 and 2026, then the first phase through 2040.
* **Classes 6–10** have multiplier strictly above 1.5. Keep the reference for 2025. Use the opening column in 2026 and 2027, then the first phase through 2040.
* From 2041 onward use the same second phase in both cases. For the 2070 extension keep the final priorities for another ten years.

### How much information about delays is necessary?

Even with only the corners of the three continuous inputs, **none** of the 2,187 openings can start in 2026 in class 5. None can start in 2025 in class 6. A policy restricted to one of those start dates must distinguish the two classes. The shift corresponds to an increase from three to four years for technologies whose normal lead is two years. The calendar rule does not imply a universal economic threshold.

E21 lets each opening vector use **any** binary start map over all eleven classes. This produces $2187\times2^{11}=4,478,976$ policies. Only 816 survive the corner constraints. To bound all start maps for one vector it suffices to exhibit one construction class and two adverse scenarios in it, one for each start. Each scenario either disqualifies that start or bounds its minimum saving by the incumbent value. The [4,374 paired rows](results/extension/e21_choices.csv) do this for all 2,187 vectors. The single split at 1.5 attains the optimum of the full family, **13,515.06 Mt** on the design grid.

![Opening-date choices and cumulative emissions at intermediate dates](../reanalysis/figures/energy_opening.png)

[Opening search](extension/e20_opening.py) · [Witness per choice](results/extension/e20_witnesses.csv) · [Arbitrary start maps](extension/e21_start_map.py) · [Survivors by class](results/extension/e21_starts.csv) · [First corner failures](results/extension/e21_corners.npz)

### A separate challenge over 360,448 scenarios

The second challenge uses a new scramble of 32,768 points per class. At each year-end from 2025 we compare the four cumulative quantities to their matched references. The 1% service margin applies at the stated endpoint under delayed construction.

| Rule | Through | Scenarios with an interim emissions excess | Scenarios failing any test | Minimum cumulative saving (Mt) |
|---|---:|---:|---:|---:|
| Two phases | 2060 | 58,269 | 58,269 | 13,702.08 |
| With opening rule | 2060 | 0 | 0 | 13,493.17 |
| Two phases | 2070 | 58,269 | 58,269 | 35,729.67 |
| With opening rule | 2070 | 0 | 0 | 36,946.30 |

Through 2060 the stronger service and emissions path sacrifices 208.91 Mt in the observed minimum saving. Extending the same decisions to 2070 reverses the ranking. The two horizons use the same scenario draws. A row counts a scenario once, however many times an excess occurs. These are numerical stresses of a model. The counts do not estimate real-world probabilities.

[E20 summaries](results/extension/e20_summary.csv) · [Cumulative differences on extreme paths](results/extension/e20_prefixes.csv)

## 4. Where does the carbon saving come from?

Industrial emissions and the carbon sink cancel in the paired comparison. Multiply the changes in coal and gas generation by their model emission factors per TWh. The residual change is direct fuel use. The following entries average the 360,448 paired scenarios equally and are in Mt of cumulative CO₂. They decompose a mean, so they should not be added to the worst-case values above.

| Rule and date | Coal generation | Gas generation | Direct use | Net change |
|---|---:|---:|---:|---:|
| Two phases, 2032 | −625.6 | +29.2 | +271.4 | −325.0 |
| Opening, 2032 | −611.4 | +10.7 | +180.4 | −420.4 |
| Two phases, 2060 | −25,168.4 | +5,110.4 | +2,981.9 | −17,076.1 |
| Opening, 2060 | −24,912.7 | +4,869.9 | +2,667.6 | −17,375.2 |

The opening rule actually displaces **less** coal on average through 2032. The lower net total comes from smaller increases in gas-fired generation and direct fuel emissions. This accounting identity cannot isolate a single causal driver because several order priorities change jointly. By 2032 even the largest cumulative emissions difference in the new sample is a reduction of 52.8 Mt. The maximum for the original two phases is an increase of 71.7 Mt. The two maxima can occur in different scenarios.

[Annual decomposition](extension/e22_profiles.py) · [Class-by-year estimates](results/extension/e22_profiles.csv)

## 5. Calculation and scope

Run these commands from the project folder. The inputs are the original simulator, its 2024 calibration, the 2025 commissioning observations and the E7 lead classes. E17 also compares all 15,606 archived E15 differences. Results were calculated with Python 3.13.5. Six Numba threads were used for the parallel loops. The ordering of scenarios is fixed.

~~~sh
python -m pip install -r support_material/requirements.txt numba==0.65.0
python extension/e17_annual.py
python extension/e18_timing.py
python extension/e19_challenge.py
python extension/e20_opening.py
python extension/e21_start_map.py
python extension/e22_profiles.py
~~~

[The numerical loop](extension/e17_annual.py) specialises the [annual simulator](support_material/src/v6_annual.py) to the policy scenario. It retains the original 2025 commissioning queue, annual acceptance constraint, inventory, conditional thermal order, investment feedback and construction schedule. The largest absolute difference from any archived E15 net emissions contrast was below $5\times10^{-10}$ Mt. The extreme paths in E19 and E20 also pass through the original annual transition. Feasibility tolerances are $10^{-6}$ TWh for electricity, $10^{-6}$ Mtce for fuel, $10^{-8}$ trillion CNY for spending and $10^{-6}$ Mt for interim carbon. Objective comparisons allow $10^{-7}$ Mt.

In the E18 archives the policy ID is the array index. Integer division by 256 and the remainder index the two eight-bit masks in lexicographic order. The array named **witness** indexes the common scenario table starting from zero. **delta** gives the four paired differences there in the order electricity, direct fuel, spending, net CO₂. **violation** flags a disqualifying observation. **winner_delta** contains all scenarios for the selected policy. For E21 the corner array indexes opening ID, construction class and the decision to wait. An entry of −1 means all eight corners passed.

The E19 and E20 sequences use SciPy's scrambled Sobol engine with seeds 1,209,147 and 879,421 respectively. They are separate numerical experiments. E22 reuses the latter scenarios to explain the results. Endpoint grids, corner tests and low-discrepancy draws cannot establish a bound over a continuous range with changing dispatch order. The one-bit rule assumes the construction class can be distinguished at approval. The reported optima apply to the stated menus, initial conditions, annual model and finite scenario grid.
