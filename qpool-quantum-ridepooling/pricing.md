# How much extra driving is one more request worth?

[Next study](commitments.md) · When the quota rises one request at a time, how many earlier admissions must the dispatcher withdraw?

Assign a time value to serving one more request, holding the fleet, requests and earlier commitments fixed in each of 435 dispatch periods. The competition uses 125 minutes. With ties favouring more requests, **32 minutes already reaches the maximum total**. At 20 minutes the solutions serve 1,351 of the 1,407 attainable request opportunities.

[All price intervals](results/extension/e5_frontier.csv) · [Aggregate quotes](results/extension/e5_prices.csv) · [Construction](extension/e5_dispatch_certificates.py) · [Exact integer checks and calculator](extension/e5_price.py)

![The price staircase across all snapshots and the non-unit jumps in one five-minute period](../reanalysis/figures/dispatch_prices.png)

A dispatcher can change the relative value of a new request without changing the vehicles' current commitments. Let $R(x)$ be the number of additional requests and $T(x)$ the additional planned driving time in seconds. For time value $p\ge0$ in seconds per request, choose a conflict-free set of candidate insertions to maximise

$$
p R(x) - T(x).
$$

The original utility $R-0.08T/600$ implies $p=7{,}500$ seconds. A breakpoint is a trade between entire packings. With eight vehicles in five-minute period 1, the schedule moves from $(R,T)=(2,360)$ to $(6,2040)$ at $p=420$ seconds. Four additional requests enter together. A one-request-at-a-time argument could miss this exchange.

| Minutes per request | Request opportunities | Extra vehicle hours | Periods below maximum count |
|---:|---:|---:|---:|
| 10 | 737 | 63.92 | 312 |
| 15 | 1,153 | 154.18 | 185 |
| 20 | 1,351 | 212.03 | 54 |
| 30 | 1,406 | 232.57 | 1 |
| 32 | 1,407 | 233.10 | 0 |
| 125 | 1,407 | 233.10 | 0 |

The last breakpoint occurs in `f16_e60_s11`, period 13. The best plan with one request adds 1,020 seconds. Two requests require 2,940 seconds. Their difference is 1,920 seconds. All quotes favour more requests at exact ties. With any larger positive price above the final breakpoint, every period attains its maximum count and minimises additional driving at that count.

## Computing the entire curve

Each feasible packing contributes a line. For two optimal points $u,v$ with distinct request counts, evaluate their intersection $p=(T_v-T_u)/(R_v-R_u)$. If a new packing wins, its request count falls between the two and the search splits there. If the two tie for the maximum, they meet on the upper envelope. Sort the resulting vertices, omitting intermediate collinear ones. The [1,086 breakpoints](results/extension/e5_envelopes.jsonl) determine all 1,521 intervals over 435 snapshots.

The extrema also have finite certificates. The initial solution has zero extra driving and hence wins at zero. At $p=1+\sum_j T_j$ seconds, one more request outweighs any possible extra driving. The optimum there has maximum count, so it remains optimal for all larger prices. Inside each interval, a line that beats every alternative at both endpoints beats them throughout.

## Why these integer objectives can be certified by a continuous relaxation

At price $a/b$, give candidate $j$ the integer profit $c_j=aR_j-bT_j$. Build a clique for each shared vehicle or request. A feasible packing uses at most one candidate from any such clique. Further cliques can include candidates conflicting for different reasons. For each clique $K$, assign a nonnegative integer weight $y_K$ satisfying

$$
\sum_{K\ni j}y_K\ge 10^6 c_j.
$$

For any feasible packing, summing over chosen candidates bounds its integer profit by $\lfloor\sum_K y_K/10^6\rfloor$. The [standard-library checker](extension/e5_price.py) verifies all pairwise conflicts within each clique, all cover inequalities and a feasible matching lower bound. Checking the stored proofs requires no LP solver. It recovers integer driving seconds from the archived utilities with a tolerance of $10^{-8}$ seconds.

When constructing the proofs, the code solves a packing LP, rounds its dual weights upwards and covers any residual deficits by singleton cliques. A feasible incumbent is built greedily by decreasing LP mass and profit. If a gap remains, find maximal cliques on the fractional support and add violated rows. **At the original price**, ordinary dominance reduction leaves nonempty cores in 140 periods. The vehicle/request LP and its incumbent settle 427 periods. A total of 36 extra clique rows across the remaining eight close all eight gaps. [Counts by period](results/extension/e5_bounds.csv) · [Original-price proofs](results/extension/e5_covers.jsonl)

The method can leave a gap on other conflict graphs. It does not assert integrality for arbitrary ride pooling. These computations cover the [submitted snapshots](results/stage2/contest_replay/all_runs.csv) with 8, 16, 32 or 48 vehicles at 60 or 300 seconds, seed 11. They hold future states fixed. The results do not project a changed dispatch policy through time or measure device performance. The separate [density study](results/extension/e3_density_runs.csv) changes demand and the replay itself.

## Use a different price

Run from this directory with Python 3.11 or later. Decimal and fractional minutes are accepted. With no arguments the reader writes the frontier and aggregate price tables.

~~~sh
python extension/e5_price.py 17 20 31.5 32 125
~~~

Constructing the certificates from the saved snapshots used Python 3.13.5, SciPy 1.15.3 (HiGHS), NumPy 2.3.2, pandas 2.3.1 and NetworkX 3.5. Different optimal dual weights can certify the same objective.

~~~sh
python -m pip install numpy pandas scipy networkx
python extension/e5_dispatch_certificates.py
python extension/e5_price.py
~~~

## What a direct service quota can do

The price curves above break ties in favour of more requests. If the operator is allowed to choose **any** tied optimum, can the operator always serve exactly the desired count? To answer this we also need the plans strictly above the lower convex hull of driving time against count.

![Intermediate counts and the saving from a single exception to a common price](../reanalysis/figures/dispatch_quotas.png)

### One period at a time

Use each vehicle once. For each request subset $S$ let $F_v(S)$ be the minimum driving seconds after considering the first $v$ vehicles. Start with $F_0(\varnothing)=0$ and infinity elsewhere. A candidate itinerary $f$ on vehicle $v$ serves $A_f$ in extra time $t_f$. The recurrence is

$$
F_v(S)=\min\left\{F_{v-1}(S),\min_{f:A_f\subseteq S}
\left[F_{v-1}(S\setminus A_f)+t_f\right]\right\}.
$$

The second minimum is over that vehicle's itineraries. The [implementation](extension/e6_quotas.py) checks that shared requests and vehicles exhaust the recorded conflicts. This makes the subset a sufficient state. The largest snapshot has 16 distinct candidate requests, despite having as many as 264 candidate itineraries across the study. Take the minimum at each cardinality to obtain $T(k)$. A point can win at some nonnegative price if and only if a supporting line of nonnegative slope touches it. Keep all collinear ties. The lower hull starts at $(0,0)$ and no driving time is negative, so its slopes are nonnegative.

| Independent choice | Number of feasible counts including zero | Counts that no price attains | Quotas with a strict time saving | Largest saving |
|---|---:|---:|---:|---:|
| Each of 435 periods separately | 1,842 | 94 | 92 | 14 min |
| Periods pooled within each of eight runs | 1,415 | 48 | 48 | 14 min |
| All 435 periods pooled | 1,408 | 47 | 47 | 14 min |

For minimum quota $q$ compare the least time at any count $k\ge q$ to the least time at such a count attainable by a price. This comparator can exploit all ties. In 74 individual periods some feasible count is unattainable. In two of the 94 instances an attainable larger count costs the same. A strict time saving compares plans that both satisfy the service floor and can differ in the number of passengers served.

In `f8_e300_s11`, period 1, counts 2 through 6 cost 6, 13, 21, 27 and 34 minutes. Counts 2, 3, 5 and 6 all tie at seven minutes per request. Four lies one minute above their line. A direct quota of four costs 21 minutes. The cheapest price-optimal plan meeting the floor takes five and costs 27. The [individual table](results/extension/e6_quotas.csv) includes zero-based itinerary indices from each original snapshot. The [pooled table](results/extension/e6_pooled.csv) combines periods by adding times and minimising over splits of the count.

### A price and at most one exception

Pooling here is an offline calculation on independent decisions. The snapshots may share people and histories. The pooled totals count opportunities and **do not describe a continuous fleet trajectory**. Pooled quotas can represent service requirements across a collection of independent dispatch problems.

For any common price $p\ge0$, the lower bound on the time for quota $q$ is

$$
L_p(q)=pq+\sum_i\min_k\{T_i(k)-pk\}.
$$

Each itinerary takes a whole number of additional minutes. Thus $60\lceil L_p(q)/60\rceil$ seconds is also a lower bound. For each distinct price breakpoint, the [construction](extension/e7_quota_pricing.py) draws on the E5 bounds for each minimum. It tries all tied counts and allows at most one period to depart from a tied optimum by **less than 60 seconds in reduced cost**. A short dynamic program adds the count deviations from the smallest tied choices. For a given total deviation, keep the smallest excess. A zero excess leaves the exception available. Every positive excess has consumed it.

The resulting feasible plans meet the rounded lower bound at **all 1,408 pooled quotas**. This establishes optimality for the recorded instances. For 1,361 counts the price alone suffices, with coordinated ties. For the other 47 a single exception is necessary and sufficient. The excess over the unrounded bound is 30 seconds at 45 counts, 20 seconds at one and 40 at another. At a quota of 1,080 a price of 870 seconds gives a lower bound of 489,570 seconds. Rounding gives 489,600, attained with one exception. Pure pricing needs 490,440 seconds and serves 1,081. The [per-quota data](results/extension/e7_quotas.csv) identify the exception.

The integer bound always holds on this time grid. Its attainment by one exception is empirical. The single-period example above has a 20-minute bound for four requests and needs 21. Independent periods can absorb some indivisibilities that survive in isolation.

From the QPool directory, the following commands use only the Python standard library and the stored snapshots and E5 results.

~~~sh
python extension/e6_quotas.py
python extension/e7_quota_pricing.py
python extension/e7_quota_pricing.py 1080 > dispatch_1080.csv
~~~

The final command returns one row per period. An empty selection leaves the new requests unassigned and preserves existing commitments.

## Can the dispatcher designate the periods in advance?

Among the 1,408 pooled quotas, 47 need one departure from the common price. Keep the minimum driving time fixed and ask which period could supply that departure. At a price of `a/b` minutes per request in lowest terms, each period's excess above its best priced cost is an integer multiple of `1/b`. The total excess is less than one minute because the rounded bound is attained. Track the total requests, the scaled excess and the number of periods with positive excess. At each state add the numbers of count vectors and take the union of the possible locations. [Derivation](../reanalysis/common_prices.pdf) · [Count vectors and periods](../reanalysis/results/dispatch_overrides.csv)

For 46 quotas every optimal allocation requires one override at the reported price. At 471 requests and 20/3 minutes per request, 83 allocations need one and 578 need two. These are distinct vectors of counts across periods. Routes tied within a period count once.

The best single period covers 44 of the 47 quotas at the published prices. Exactly [271 pairs](../reanalysis/results/dispatch_pairs.csv) cover all 47. Allowing the price to change adds [30 quota–period combinations](../reanalysis/results/dispatch_alternatives.csv) and raises the number of [covering pairs to 276](../reanalysis/results/dispatch_pairs_any_price.csv). The best single period still covers only 44. Thus two designated periods are necessary and sufficient when at most one can depart from the price per plan.

To check all nonnegative prices, it suffices to test zero and the nonnegative intersections of the local cost lines. A fixed set of locally optimal counts continues to minimise cost at a closed endpoint of its common price interval. For each potential override, a bit set records every sum of tied counts in the other periods. An override is feasible if the remaining count is reachable and the combined cost is optimal. The [calculation](../reanalysis/common_prices.py) uses integers for this comparison.

The first pair in the table ranked by overlap is period 10 of `f16_e300_s11` and period 16 of `f48_e300_s11`. Period indices start at zero. Either period works for 40 quotas. Run from the portfolio root with the standard library to generate [the restricted plans](results/extension/e7_fixed_pair.csv) and the selected itineraries at any one quota.

~~~sh
python reanalysis/common_prices.py
python qpool-quantum-ridepooling/extension/e7_quota_pricing.py --fixed-pair
python qpool-quantum-ridepooling/extension/e7_quota_pricing.py 471 --fixed-pair > dispatch_471.csv
~~~
