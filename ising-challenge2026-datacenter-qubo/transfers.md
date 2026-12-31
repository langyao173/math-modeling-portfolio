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

The two runs that solved the capped MILPs and then attempted the uncapped integer problem were stopped after 280 minutes (E5) and 249 minutes (E6) of total elapsed time. Neither uncapped search supplied an integer optimum. The exact dynamic program below solves both cases. E7 prices the recovered assignments independently using rational arithmetic.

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

Enter a cap and a nonnegative demand charge in the [peak calculator](https://langyao173.github.io/math-modeling-portfolio/peak.html). To work offline, download the [standalone HTML file](results/extension/peak.html) and open it locally. The same calculation is available as a standard-library [Python command](extension/e11_quote.py). Both implementations select from the same 2,588 priced schedules. At 32 kW and USD 0.10 per kW the selected schedule reaches 31.962336 kW, with USD 81.636081706 in risk cost and USD 84.832315306 including the charge.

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

## 7. How many job assignments have to change?

Suppose the operator draws up a plan for each possible capacity before executing any jobs. Compare the assignments for two limits using Hamming distance, the number of jobs whose action changes. A job that changes at three transitions contributes three to the sum. For a sweep of the capacity range, count transitions between successive intervals once. These totals describe the schedule as a function of capacity. They are not observations of how often an operator would replan.

![Changes over the entire power range and the largest single change](../reanalysis/figures/revisions.png)

**E12. Equivalent assignments.** The 2,588 stored solutions contain 1,260 distinct load profiles. Different counts can give exactly the same 24 loads. For each hour, enumerate the counts on transfers whose earlier endpoint is that hour. Group these choices by their net outflow, using a negative sign for a reverse transfer. Match the required net flow, pass the remaining changes to later hours and continue. This finds 3,794 count vectors for the recorded profiles, including changes to the individual flows on links.

There is a useful distinction between groups and jobs. If a group switches $a$ jobs at one limit and $b$ at another, at least $|a-b|$ jobs must change. Order jobs within each group once and switch the first $k$ whenever the count is $k$. The lower bound then holds with equality for **all** pairs of limits simultaneously. This works because the cost guard remains slack even with every retained alternative selected. The edit distance between count vectors is therefore their ordinary sum of absolute differences.

For tolerance $\epsilon$, a plan with risk $C_i$ and peak $a_i$ covers $[a_i,b_i]$ where $b_i$ is the last E10 capacity whose lower bound is at least $C_i-\epsilon$. A plan covering the final capacity can continue forever. Minimise the number of plans first, or minimise changes first, breaking ties with the other quantity. In either case there is a solution with strictly increasing right endpoints. If a later interval ends no farther to the right, keep its predecessor through that interval instead. The triangle inequality prevents an increase in total changes. Consecutive intervals may touch at adjacent integer ticks. This gives an acyclic shortest-path problem.

| Excess risk allowed (US cents) | Minimise number of plans, then edits | Minimise edits, then plans | Minimise largest single change, then edits |
|---:|---:|---:|---:|
| 1 | 457 plans, 17,043 edits | 17,035 edits, 458 plans | 149 at once, 17,141 edits |
| 2 | 245 plans, 10,067 edits | 9,981 edits, 255 plans | 148 at once, 10,021 edits |
| 3 | 176 plans, 7,590 edits | 7,398 edits, 183 plans | 148 at once, 7,444 edits |
| 5 | 118 plans, 5,412 edits | 5,356 edits, 125 plans | 147 at once, 5,362 edits |
| 10 | 70 plans, 3,463 edits | 3,408 edits, 77 plans | 145 at once, 3,502 edits |

The original one-cent cover uses 457 plans and 17,934 edits under the same job ordering. Optimising the path with the original group counts brings the total down to 17,366. Equivalent counts save another 323. [All comparisons](results/extension/e12_changes.csv) · [Capacity paths](results/extension/e12_paths.csv) · [Implementation](extension/e12_reschedule.py).

**E13. Smallest possible largest change.** An intermediate plan can split one large revision into two smaller revisions. Removing it by the triangle inequality can increase the largest change. Allow a move back to a shorter interval. If plan $i$ first becomes reachable at tick $t$, plan $j$ can follow at $u=\max(t+1,a_j)$ provided that $u\le\min(b_i+1,b_j)$ and their distance fits the edit limit. Earlier arrivals can always wait. A priority queue therefore finds the farthest tick reachable at a proposed limit. Binary search gives the smallest feasible limit. Among paths attaining it, keep a cheaper arrival and any more costly arrival reaching the same plan earlier. A label dominated on both counts can be discarded.

Under the one-cent tolerance, 148 changes per step can cover through **33.252767 kW**. The next tick requires a larger move. A limit of 149 covers the whole range. This result uses the stored load profiles and the specified interval bounds. It concerns adjacent capacity ticks. Skipping intervals can require larger jumps, and changing a demand charge can select a different path. [Bottlenecks](results/extension/e13_bottleneck.csv) · [Schedules](results/extension/e13_paths.csv) · [Algorithm](extension/e13_bottleneck.py).

## 8. A one-tick change that requires 99 revisions even outside the catalogue

Take adjacent limits **35.381855 and 35.381856 kW**. The E13 path changes 148 jobs here. Allowing any feasible schedule at each limit changes the answer. Among pairs whose risk costs lie within one US cent of their respective optima, **99 changes are necessary and sufficient**.

![Load differences for two schedules and the search ruling out a pair with at most 98 edits](../reanalysis/figures/revision_jump.png)

| Capacity (kW) | Attained peak (kW) | Risk (USD) | Maximum excess over optimum (USD) |
|---:|---:|---:|---:|
| 35.381855 | 35.004288 | 81.535394316 | 0.009146092 |
| 35.381856 | 35.381856 | 81.493791144 | 0.006842885 |

The two loads differ by a net gain of 15.136 kW in slot 11, with reductions of 12.882 and 9.583 kW in slots 9 and 5. The one-milliwatt change is the resolution of the encoded capacity. The experiment locates a discrete threshold in the model. It does not measure the precision of a power meter. Section 9 embeds this pair in a path covering every feasible capacity.

[Job-by-job assignments](results/extension/e14_jobs.csv) · [Exact costs](results/extension/e14_schedules.csv) · [Prices and count vectors](results/extension/e14_witness.json) · [Search by hour](results/extension/e14_search.csv) · [Proof calculation](extension/e14_revisions.py)

### The upper bound uses the original tariff

The two action lists differ on 99 jobs. The [calculation](extension/e14_revisions.py) reconstructs each load vector, evaluates the five scenarios with rational arithmetic and compares each cost to an E10 **lower** bound. Both costs are below that lower bound plus one cent. It suffices to find any such pair.

### The lower bound searches a larger feasible set

For side $s$ let $U_s$ be a feasible upper bound on optimal risk. Let $c_s$ be the integer lower tariff summed in E10, in units of $1/S$ dollars with $S=10^{15}$. Every qualifying schedule necessarily satisfies

$$
c_s\le M_s=\lfloor S(U_s+0.01)\rfloor.
$$

This direction allows slightly too many schedules. First compute minimum prefix and suffix costs at every crossing state. Reject a state only when their sum exceeds $M_s$. Reversing a transfer uses the same sweep because $(-y)-(-x)=x-y$. All class decompositions of a flow are retained at the hour where its link begins.

Give increment $k$ in group $g$ an integer price $w_{gk}$ with $|w_{gk}|\le Q=10^6$. Write $\Phi(x)=\sum_g\sum_{k=1}^{x_g}w_{gk}$. The common ordering of jobs implies

$$
\Phi(x)-\Phi(y)\le Q\lVert x-y\rVert_1.
$$

Use opposite signs on the two sides. With positive integer multipliers $u_s$, the additive charge for the first side is $\lfloor S w_{gk}/u_0\rfloor$ per increment. On the second it is $\lfloor -S w_{gk}/u_1\rfloor$. Denote the sums by $A_0,A_1$. The two independent priced minima $v_s=\min(c_s+A_s)$ give a lower bound on edits

$$
B=\frac{\sum_s u_s(v_s-M_s)}{QS}.
$$

To see this, multiply the two inequalities $v_s\le c_s+A_s$ by $u_s$, use $c_s\le M_s$ and round the increments down before applying the bound on $\Phi$. The supplied prices give $B=94.58449\ldots$. The prices accelerate the search. They need not solve a dual problem exactly.

For a proposed limit $D=98$, at most $(D-B)QS$ remains above these minima. A side whose priced prefix plus suffix exceeds its minimum by more than this amount divided by $u_s$ cannot occur in a qualifying pair. Apply the same test to an individual transition and to alternate count decompositions. On each paired step let $d$ be the fewest edits for the two chosen flows, $c_{s,h}$ the hourly integer tariff and $V_{s,h}$ the minimum priced suffix before that hour. The step contributes

$$
QSd+\sum_s u_s\big(c_{s,h}+V_{s,h+1}-V_{s,h}\big)\ge0.
$$

The suffix inequality and the increment-price inequality prove nonnegativity. Summing telescopes, so a qualifying pair cannot spend more than the remaining allowance. At a fixed pair of crossing states keep nondominated triples of the two cumulative lower tariffs and cumulative edits. They determine the accumulated priced contribution as well. The future depends only on the crossing states, and every group is charged exactly once. After processing slot 17 no triple survives. This rules out 98 or fewer edits even in the enlarged set.

The optional [search for prices and schedules](extension/e14_find.py) begins with group prices, refines them into increment prices by adding violated schedules to a linear program, then alternates penalised schedule searches across sides. It uses seed 9203 for the last search. Any resulting candidate must still satisfy the integer and rational bounds above. The supplied proof uses the fixed integer witness, independently of how it was found.

### Commands for the scheduling extensions

From the project directory, E12 and E13 need only the standard library. E14 uses the E10 environment with NumPy and Numba. The optional price search additionally uses SciPy.

~~~sh
python extension/e12_reschedule.py
python extension/e13_bottleneck.py
python extension/e12_reschedule.py 32 --priority largest --cents 1 > jobs_at_32_kw.csv
python extension/e14_revisions.py
python extension/e14_find.py > candidate_pair.json
~~~

## 9. The exact revision limit when the next cap is unknown

The first schedule must be chosen **before** the next cap is known. All 588 jobs still need a valid action. At every feasible cap the five-scenario risk must be within USD 0.01 of the minimum there. Measure the distance between schedules by the number of jobs whose action changes. All decisions are made before execution.

For any positive integer step limit $s$ in milliwatts, allow the new cap to move either way by at most $s$ ticks. The following values minimise the largest possible revision, over the entire feasible range from 24.603648 kW upward.

| Maximum step | Smallest possible worst revision |
|---|---:|
| 1 through 4,416 ticks (up to 4.416 W) | **99 jobs** |
| 4,417 through 10,000 ticks (up to 10 W) | **100 jobs** |

For a zero change the same schedule suffices. Larger steps remain open. These statements refer to the integer cap in the model. The quoting program rounds a real-valued input down to an integer tick.

![Edit counts across the full power range and near the critical change](../reanalysis/figures/dispatch_steps.png)

### Constructing one policy over the full range

The earlier E13 path uses only schedules associated with archived load profiles. It changes more than 99 actions at twelve transitions. E15 adds schedules that need only satisfy the one-cent allowance. For most transitions, use the E14 priced dynamic program to search near an interpolation of the two count vectors. A small weight on distance breaks tariff ties and a larger weight can trade some tariff slack for fewer edits. At 33.252768 kW the search places two plans before the jump. At 42.054432 kW it uses both sides. The E14 schedules anchor the hardest transition. The search is constructive. Its stopping rule plays no role in the lower bound.

Each offer on an interval $[l,r]$ passes two independent tests. Reconstruct its job actions and check the peak at $l$. Evaluate its exact rational tariff against a lower bound at $r$ or a higher cap. The optimal risk can only fall as the cap rises. The last offer uses the unrestricted lower bound. Hence both tests hold throughout the interval. For a pair of disjoint ordered intervals the smallest step between them is the distance between their inward endpoints. Check **every** pair within 10,000 ticks of one another, including those separated by other intervals. The ordering of jobs within a group is fixed, so the sum of absolute count changes equals the number of altered actions for these offers.

The resulting [476 offers](results/extension/e15_ramps.csv) attain the two upper bounds with the [same path](results/extension/e15_ramps_jumps.csv). The one-tick E14 lower bound already settles the first range.

### Why one more milliwatt costs one more revision

Let the starting cap be $a=35.381855$ kW. The next cap could be $b=35.381856$ or $c=35.386272$ kW. Consider these four qualifying schedules.

| Plan | Cap | Group 67 | Group 76 | Edits to B | Edits to C |
|---|---:|---:|---:|---:|---:|
| A | $a$ | 0 | 1 | 99 | 100 |
| A2 | $a$ | 2 | 1 | 102 | 99 |
| B | $b$ | 0 | 1 | 0 | 9 |
| C | $c$ | 2 | 1 | 9 | 0 |

The rows alone show that each pair of caps can be served separately with at most 99 revisions. They cannot establish impossibility because the starting and destination schedules could both change. E16 therefore tests all feasible alternatives.

1. Exclude starts with a positive count in group 67 from any qualifying pair for $a,b$ with at most 99 revisions.
2. Exclude starts with counts $(0,0)$ in groups 67 and 76 from the same problem.
3. Group 76 contains one job. Every remaining start has counts $(0,1)$. Exclude these starts from the problem for $a,c$ with at most 99 revisions.

On each branch, add a one-dollar penalty in the *priced lower-bound calculation* for each forbidden first-side group count. Any allowed path pays zero, so the priced minimum remains a valid bound for that branch. Filter the forbidden counts explicitly in the joint search. All three relaxed sets of pairs are empty by hour 17. The [hourly counts](results/extension/e16_exclusions.csv) retain the lower bounds as integer ratios. This exhausts the possibilities for the starting schedule.

The second destination is 4,417 ticks away. No rule observing just the current cap can guarantee 99 for both destinations, even if the second schedule is chosen freely after the change. The same argument covers a controller with memory facing these possibilities on its first move. The construction works on repeated moves. Thus the bound is sharp for arbitrary sequences of permitted steps.

[Four schedules and rational costs](results/extension/e16_pairs.csv) · [Second set of prices](results/extension/e16_prices.json) · [Proof](extension/e16_fork.py) · [Offer construction](extension/e15_generate.py) · [Additional endpoint bounds](results/extension/e15_bounds.csv)

### Reducing total disruption

A planner may also care about the sum of revisions when increasing the cap through every offer. E17 revisits one interval at a time with its neighbours fixed. If their group counts are $u$ and $v$, the contribution of count $x$ to the two incident distances is

$$
|u-x|+|x-v|=|u-v|+2\,{\rm dist}(x,[\min(u,v),\max(u,v)]).
$$

Use distance to this box as an extra integer index in the hourly dynamic program. Try cheaper detours first and accept only a strict decrease compatible with both step bounds, including jumps across multiple offers. Round the tariff allowance inward when proposing a schedule and check the published path with the exact tariff. At the endpoints use the only neighbour twice. The total is a nonnegative integer, so repeated sweeps terminate.

| Path | Offers | Worst adjacent change | Total over an increasing sweep |
|---|---:|---:|---:|
| E13 archived profiles | 461 | 149 | 17,141 |
| E15 connected path | 476 | 99 | 17,345 |
| E17 reduced total | 472 | 99 | 9,795 |

Four adjacent duplicate offers have been merged. The improvement from E15 is 43.5%. The total is a feasible upper bound. Keeping one low-tariff candidate per distance can miss another candidate that meets a neighbouring step limit. The exact minimax result concerns the largest revision.

[Search](extension/e17_sweep.py) · [Six passes](results/extension/e17_iterations.csv) · [Reduced path](results/extension/e17_sweep.csv) · [Worst steps](results/extension/e17_sweep_jumps.csv)

### Using the paths

The first command prints only the changed jobs. Omit the previous cap for all jobs, or omit the sweep switch for the original E15 path. Use the same path for both caps. Reading the offers and checking them uses the standard library. The search and proof use the E14 environment. The last command generates a candidate price vector independently of the archived proof.

~~~sh
python extension/e15_ramps.py 35.386272 --previous 35.381855 --sweep
python extension/e15_ramps.py
python extension/e15_ramps.py --sweep
python extension/e15_generate.py
python extension/e16_fork.py
python extension/e17_sweep.py
python extension/e14_find.py --second-cap 35386272 > candidate_prices.json
~~~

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
