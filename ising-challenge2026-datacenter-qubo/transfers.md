# Exact cost and minimum peak for a 588-job schedule

The lowest peak compatible with the minimum risk cost is **43.436832 kW**. Completing every job requires only **24.603648 kW**. Keeping the transfers across each hour boundary and scanning sliding minima on tariff segments solves the secondary objective that reached its time limit in the original study. [Job assignments](results/extension/e8_jobs.csv) · [18 exact capacity evaluations](results/extension/e9_prices.csv)

Group moves by their two hours and transferred power. The resulting 134 integer counts describe the load of 588 jobs. For every permitted schedule, the scenario combining a green energy shortage with high peak prices is the most expensive. Without a power cap, independent hourly bounds give a negative lower bound on its smallest advantage. A single shadow price for conserved energy raises that bound to **USD 3.054**.

[Reduction](extension/e5_slot_transfers.py) · [Reachable loads](extension/e6_reachable_loads.py) · [Exact price certificates](extension/e7_energy_certificate.py) · [Original study](README.md)

## 1. Represent actions by integer transfers

Select one real action for each of 588 jobs and constrain the sum of action costs to be within one dollar of the cheapest assignment. Use the cheapest action of each job as its origin. Additional action costs are nonnegative.

* Of 1,341 real actions, 184 exceed the entire extra budget individually. The 569 surviving alternatives use at most **820,584 microdollars** even if all of them are selected. The cost guard is redundant after this elimination.
* Each job now has at most one alternative. Its change in power is precisely $q_j(e_v-e_u)$ on two of the 24 hourly slots. Group by identical vectors. In group $j$ use an integer $0\le x_j\le n_j$ to specify how many jobs take the alternative.
* The resulting 134 counts give $L=L^0+Ax$. Every integer vector in these ranges has a job-level realisation. Any optional peak cap is imposed on $L$. All feasible schedules have $\sum_t L_t=0.444424704$ in the hourly MW convention, hence 0.444424704 MWh of controlled energy.

The [jobs](results/extension/e5_jobs.csv), [transfer columns](results/extension/e5_groups.csv), [slot data](results/extension/e5_inputs.csv) and [counts](results/extension/e5_structure.csv) are sufficient to reconstruct schedules from the reduced problem. Grouping is valid because the objective depends on the total loads and the action-cost guard has already been discharged.

## 2. From five scenarios to one tail

For scenario $s$, write $C_s(L)=\sum_t c_{st}(L_t)$. With renewable generation $R$, price $p$, reference load $b$, flexibility target $f$ and penalty $k$, each cost is

$$
c(z)=p(z-R)_++5(R-z)_++k\left[f-(b-z)_+\right]_+.
$$

Every scenario has mass at least 5%, so the upper 5% tail mean equals the largest cost. Let $w$ denote `green_short_peak_price`. For any competitor $s$ and any scalar $a$, conservation gives

$$
C_w(L)-C_s(L)\ge
a E+\sum_t\min_{\ell_t\le z\le h_t}\left[c_{wt}(z)-c_{st}(z)-az\right],
\qquad E=\sum_tL_t .
$$

The minimum only needs the endpoints and the kinks $R,b-f,b$ from both scenarios. With $a=0$ the intervals act independently. Negative margins at zero can arise because these intervals allow **mutually incompatible energy totals**.

**How to find the strongest constant price.** Form the lower convex hull of the gap curve in every slot. Start at the minimum load in each slot and fill hull segments in ascending order of slope until total load reaches $E$. A slot's slopes are increasing, so this respects its segment order. At the last slope, every slot minimises the tilted gap on its convex hull. The same minimum holds on the original knots. Thus the filled primal relaxation and the constant-price lower bound agree. This proves that no scalar can improve the bound, while the original integer schedule can have a larger margin.

| Competitor | Without peak cap, independent boxes | Optimal price | Certified gap | Gap with peak cap |
|---|---:|---:|---:|---:|
| Evening stress | −0.4896 | 25.7121 | 3.0540 | 5.5381 |
| Midday solar shortfall | 1.8073 | 29.9975 | 6.0123 | 7.8993 |
| Nominal | 2.9019 | 42.9914 | 12.7005 | 12.8918 |
| High renewables, low price | 4.5492 | 71.2171 | 21.2927 | 21.6155 |

Gaps are in USD and the price column is for the uncapped problem. The capped column uses its own optimal prices. [Rational prices and bounds](results/extension/e7_certificate.csv) use the published decimal coefficients exactly. Earlier [fixed-price witnesses](results/extension/e5_free_bounds.csv) suffice to establish dominance. The optimal prices quantify how much the conservation constraint buys. They are specific to the instance.

## 3. Two ways to solve the reduced schedule

Now the objective is a sum of hourly tariffs $\sum_t(\sum_s p_s c_{st}+c_{wt})(L_t)$. Each is convex on either side of the reference load. At slots crossing the reference, split the load between two branches with active masses $1-y,y$ and $y\in\{0,1\}$. A branch over $[\ell,h]$ with mass $d$ carries load $u\in[d\ell,dh]$. For each supporting line $az+b$ on that branch charge at least $au+bd$. This is the perspective formulation used in [E5](extension/e5_slot_transfers.py).

An integer restriction sharpens the relaxation. From a slot's lowest attainable load, every incident job either adds a fixed number of ticks or adds zero. Shift and union a bit set for each job after division by the common tick divisor. Within each linear segment, retain just the first and last attainable levels. Interpolation through these points agrees with the original tariff on every attainable load, even though it can differ in an unreachable gap. The [capped support table](results/extension/e6_capped_support.csv) records this compression. The slot supports are necessary conditions. The shared transfer counts still enforce joint feasibility.

| Peak constraint | Continuous counts with branch indicators | After support tightening | Integer objective |
|---|---:|---:|---:|
| Submitted peak | 81.716410 | 81.729383 | 81.819906 |
| None | 80.829284 | 80.842588 | 80.873589 |

The integer column gives the original [E1 optimum](results/extension/e1_full_exact.json) at the corresponding peak condition. The lower bounds keep the branch indicators integral while relaxing the 134 transfer counts. Under the peak constraint the [aggregate MILP](results/extension/e5_capped.csv) has 239 variables, 153 integers and 268 constraints, compared with 1,739 variables, 1,365 integers and 1,153 constraints in E1. It visits 1,233,630 nodes. Adding support cuts improves the bound but visits 1,777,000 nodes. The reduction in decision dimension did not produce a corresponding reduction in search effort. The dominance proofs are rational. The MILP optimality statements rely on numerical solver tolerances.

## 4. A sliding minimum solves the whole instance with exact prices

The peak tie-break in [E1](results/extension/e1_full_exact.json) reached the 1,500-second time limit. This part asks for the smallest peak that still attains the minimum risk cost, allowing either no increase or the original USD $10^{-6}$ tolerance. We obtain **43.436832 kW** in both cases. If completion is the sole objective, the smallest feasible peak is **24.603648 kW**.

[Exact dynamic program](extension/e8_cut_sweep.py) · [Assigned actions](results/extension/e8_jobs.csv) · [Objective fractions](results/extension/e8_optima.csv) · [Cut sizes](results/extension/e8_cuts.csv)

### What survives a boundary?

Orient every link from the earlier hour to the later hour. A transfer in the opposite direction is a negative flow. Combine equal-endpoint groups by enumerating their attainable signed sums. Keep one vector of integer counts per sum. This is safe because any combination of allowed alternatives still satisfies the action-cost guard. The 134 groups give 49 hour pairs.

Process hours in order. At each boundary remember only the flows of links crossing it. Links entirely in the past have already been priced. Links entirely in the future are unrestricted by the prefix. Two partial schedules with the same crossing flows therefore admit the same continuations, at the same incremental costs.

At hour $t$, hold fixed the links that pass through the hour without ending there. Denote by $x$ the sum of incoming flows on links that end here and by $y$ the sum on links that start here. With baseline load $b_t$, this hour contributes $C_t(b_t+x-y)$. For each outgoing state minimise

$$
D_t(y)=\min_x\{D_{t-1}(x)+C_t(b_t+x-y)\}.
$$

Here the arguments abbreviate full boundary assignments. Equal sums on outgoing links may have different destinations and must keep separate addresses. The first and last cuts are empty. Induction on the cuts proves that the last value is the global minimum. Backtracking yields every transfer count and every job action.

### One pass per linear piece

For a shifted load $z=x-y\in[\ell,h]$, suppose $C_t(b_t+z)=m z+c$. The corresponding candidate value is

$$
c-my+\min_{y+\ell\le x\le y+h}\{D_{t-1}(x)+mx\}.
$$

Sort incoming and outgoing states by signed sum. As $y$ increases both ends of the window move right. Maintain a deque of increasing values of $D_{t-1}(x)+mx$. A new smaller key eliminates larger keys at its back because it expires no earlier. Remove expired entries at the front. Each eligible input enters once and leaves at most once per piece. The formula also works with a negative slope and with nonconvex changes between pieces.

For one block with $n$ input and $m'$ output states and $K$ pieces, the post-sort scan is $O(K(n+m'))$. This instance has at most 912,480 addresses on any cut. The formal dense transition count over 24 hours is 57,882,019,586. The sums of $K(n+m')$ are 39,723,086 with the cap and 44,342,990 without. These are sizes of lists to scan, excluding setup, sorting, deque operations and backtracking. Complexity can still grow exponentially with the number of simultaneous open links.

The input tick is $10^{-9}$ MW. The code rounds interval endpoints inward to attainable integer ticks, scales every slope and intercept by a common denominator and compares Python integers. A separate rational recomputation of the schedule under all five scenarios must agree exactly. The claim is about the decimals and integer actions in this release.

![Size of the transition calculation and minimum cost at different power limits](../reanalysis/figures/peak_cost.png)

## 5. How much peak capacity is necessary?

A smaller state suffices for feasibility. For fixed future arrivals after hour $t$, keep the smallest possible current arrival. A smaller arrival weakly relaxes this hour's upper bound. There is no additional minimum-load requirement. For each choice of longer transfers beginning here, take the smallest feasible signed flow to the next hour. This also leaves the smallest next arrival. Binary search on the peak is now exact. At 24,603,648 ticks a schedule exists, and one tick below it no schedule exists.

For the risk tie-break, the unrestricted optimum already supplies a feasible upper bound on peak. Solve the cost problem at **one tick below** the peak of this witness. Every smaller peak has a subset of the feasible schedules.

| Allowed peak (kW) | Attained peak (kW) | Minimum risk cost (USD) |
|---:|---:|---:|
| 24.603648 | 24.603648 | 88.855212790 |
| 31.646304, submitted cap | 31.646304 | 81.819906094 |
| 39.015384 | 38.974368 | 81.031564231 |
| 43.436831 | 43.065792 | 80.873801854 |
| Unrestricted | 43.436832 | 80.873588997 |

The one-tick exclusion raises the optimum by USD 0.000212856918. That exceeds both the exact and original tolerance thresholds. A one-tick change in the bound can force a much larger change in the **attained** peak because the moves are discrete. The next feasible trade can reduce peak by 0.371040 kW for this small positive premium. No physical meter resolution is assumed.

[Capacity search](extension/e9_peak.py) · [Tie-break](results/extension/e9_tiebreak.csv) · [All 18 selected caps](results/extension/e9_prices.csv) · [Corresponding group counts](results/extension/e9_counts.csv)

## 6. A one-cent guarantee at every capacity

Use the [offline calculator](results/extension/peak.html) to enter a cap and a nonnegative demand charge. Download the HTML file and open it locally. The same calculation is available as a standard-library [Python command](extension/e11_quote.py). Both implementations select from the same 2,588 priced schedules. At 32 kW and USD 0.10 per kW the selected schedule reaches 31.962336 kW, with USD 81.636081706 in risk cost and USD 84.832315306 including the charge.

**E10.** Let $V(p)$ be the optimum at allowed peak $p$. For a feasible price $U(a)$ at the smaller limit and a lower bound $L(b)$ at the larger limit,

$$
L(b)\le V(b)\le V(p)\le V(a)\le U(a)\qquad(a\le p\le b).
$$

The difference $U(a)-L(b)$ covers an entire range of limits. Start from the 18 E9 limits and split only intervals for which the difference exceeds USD 0.01. In a one-tick interval only the lower tick belongs to the interval, so use its own lower bound. The final interval uses the unrestricted optimum from E8. Every job load is a whole number of ticks, so any real capacity can be rounded down to the nearest tick.

To calculate bounds rapidly, approximate each segment $mz+c$ on integer points $\ell\le z\le h$ from below with $S=10^{15}$ and

$$
\underline c(z)=\frac{\lfloor S(m\ell+c)\rfloor+(z-\ell)\lfloor Sm\rfloor}{S}.
$$

The error is nonnegative and below $(1+h-\ell)/S$ for either sign of the slope. Sum the largest segment allowances over 24 hours to get USD 0.000000386368394. [The compiled sweep](extension/e10_capacity_menu.py) checks bounds on the integer intermediates before using 64-bit arithmetic and computes the optimum of this lower cost. It then reprices the selected actions exactly with the original rational functions. This gives a lower and upper bound at every queried limit. The 18 exact costs from E9 lie within the corresponding intervals.

**E11.** At the first uncovered tick, select the cheapest recorded plan with an attained peak no larger than that tick. Extend its range to the largest tested capacity with a sufficient lower bound. No other recorded plan covering that first tick could reach farther using these bounds. Induction gives the fewest such intervals for these particular plans and lower bounds. The [457 offers](results/extension/e11_offers.csv) cover every feasible peak limit. The largest certified gap is less than USD 0.009996.

The guarantee continues to hold for any nondecreasing charge $H$ on attained peak, even in combination with a hard cap. Let $x^*$ minimise $C(x)+H(P(x))$ and apply the guarantee at $P(x^*)$. A recorded schedule has peak at most $P(x^*)$ and risk cost at most $C(x^*)+0.01$. Its charge is no larger. The best charged schedule in the menu therefore has total cost within one cent of the global minimum. Both calculators search all recorded plans for a linear demand charge. The following examples use a cap of 50 kW.

| USD per kW | Attained peak, kW | Risk cost, USD | Total, USD |
|---:|---:|---:|---:|
| 0 | 43.436832 | 80.873589 | 80.873589 |
| 0.001 | 43.065792 | 80.873802 | 80.916868 |
| 0.10 | 32.126880 | 81.610963 | 84.823651 |
| 0.50 | 28.346400 | 82.696978 | 96.870178 |
| 1 | 28.191552 | 82.804180 | 110.995732 |
| 10 | 24.603648 | 88.855213 | 334.891693 |

The prices are decision examples. We have no measured demand charge for this site. The one-cent bound concerns the stated scheduling problem. Different jobs or tariffs require a new menu.

[Interval endpoints, rational prices and lower bounds](results/extension/e10_intervals.csv) · [Class counts](results/extension/e10_plans.csv) · [Calculator source](extension/e11_calculator.py)

## Run

For a quote, run the first command from this directory. The file named by `--output` must be new. Omit that option to print the costs and hourly loads without writing job assignments. Prices use USD per kW of actual peak.

```sh
python extension/e11_quote.py 32 --price 0.10 --output selected_jobs.csv
```

To rebuild the full interval search from the E9 tables, use NumPy 2.3.2 and Numba 0.65.0 with Python 3.13.5. Only the first command needs those packages. The other two build the compact table and offline tool from the saved results.

```sh
python extension/e10_capacity_menu.py
python extension/e11_quote.py
python extension/e11_calculator.py
```

The exact sweep needs only the standard library and the checked-in transfer tables. Run `python extension/e8_cut_sweep.py` and `python extension/e9_peak.py` in this order. The second reads the two objective fractions from the first.

Run `python extension/e7_energy_certificate.py` from this project. The standard library suffices to recompute the strongest scalar prices, recover loads independently from the 588 job assignments and the group totals, and evaluate both schedules from E8 as exact fractions. The same calculation also compares the two capped MILP schedules against the exact capped value.

To compare the two lower bounds use `python extension/e6_reachable_loads.py --bounds-only` with NumPy, pandas and SciPy. Results are available [with](results/extension/e6_capped_bounds.csv) and [without](results/extension/e6_free_bounds.csv) the cap. Omit the flag to continue to the integer search. The [capped run](results/extension/e6_capped_models.csv) includes the integer solution. To rebuild the aggregate inputs from the original job evaluator use `python extension/e5_slot_transfers.py` in the [E3 environment](README.md). The MILPs can take substantial CPU time. The aggregate solution determines load and cost, with many possible assignments of individual jobs.
