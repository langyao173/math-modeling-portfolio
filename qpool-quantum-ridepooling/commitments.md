# Who keeps a ride as the quota rises?

A dispatcher increases the number of accepted requests from 0 to 1,407, one at a time. Can everybody who has a place keep it? On the archived menus, keeping every place costs **up to 11 extra minutes** at a given quota. Allowing one withdrawal per step cuts the required allowance to one minute. Only **six** of the 1,407 increases need to use it.

[Thirty allocation paths](results/extension/e10_summary.csv) · [All 42,210 changes](results/extension/e10_paths.csv) · [Itinerary indices](results/extension/e10_options.csv) · [Period bounds](results/extension/e9_bounds.csv)

![Two exact withdrawal frontiers as the number of designated periods and the total time allowance increase](../reanalysis/figures/admission.png)

We pool 435 archived dispatch problems from eight runs, with the earlier fleet decisions in each problem fixed. The unit is a request occurrence identified by run, period and request ID. A reassignment that retains the request is free. The same person can occur in several problems. The horizontal axis in panel B counts alternative quota decisions, so the summed minutes are an area under a cost curve. They are not elapsed time on a fleet trajectory.

## E8. From a count to a commitment

For quota $q$, let $F(q)$ be the [least additional driving time](pricing.md) in minutes. Let $S_i(q)$ be the admitted set in period $i$ and $c_i(S)$ its cheapest feasible driving time. The [vehicle recursion](extension/e6_quotas.py) retains 314,379 distinct feasible sets including the empty sets. Define

$$
e_q=\sum_i c_i(S_i(q))-F(q), \qquad
w_q=\sum_i |S_i(q-1)\setminus S_i(q)|.
$$

The totals are $E=\sum_q e_q$ and $W=\sum_q w_q$. A plan at each quota must serve exactly that many occurrences. We optimise the entire sequence offline.

| Maximum withdrawals per step | Smallest possible maximum excess (min) | One attaining path | Its total withdrawals | Its summed excess (min) |
|---:|---:|---|---:|---:|
| 0 | 11 | `nested` | 0 | 3,348 |
| 1 | 1 | `single_93` | 93 | 6 |
| 2 | 0 | `exact_11` | 98 | 0 |

**Zero withdrawals.** Each period must visit every count along an inclusion chain because the global count rises by one and the last quota fills every period. At a given count, replacing a local set by the cheapest one saves at most the global excess. In period `f16_e300_s11/15` keep all sets within ten minutes of the local minimum at each count. Starting from the empty set, retain only those with a surviving predecessor. The [numbers of survivors](results/extension/e8_obstruction.csv) are 2, 4, 5, 4, 1 and **0**. Thus ten is impossible. For the upper bound choose a chain in each period by minimising its maximum deviation above the local convex envelope. Sort the edges of the lower hull of these chosen chains by slope, visiting the intermediate sets on each edge in order. Evaluating the resulting sequence gives 11. This construction certifies the maximum. We make no claim that 3,348 is the smallest possible sum for this row.

**Exact costs.** Write $R_i(k)$ for the lower convex envelope of local cost at count $k$, and $L(q)$ for the pooled envelope. On these data $F(q)=\lceil L(q)\rceil$ for every quota, and $\sum_i R_i(|S_i|)\ge L(q)$. In `f32_e300_s11/0` the costs at counts 0 to 3 are 0, 6, 11 and 15. The envelope is 0, 5, 10 and 15. The gap at one or two is an entire minute, while the global rounding slack is strictly smaller. An exact path must jump from zero to at least three in this period. Only one additional admission is available globally, so at least two earlier admissions must be withdrawn elsewhere.

## E9. How often must the dispatcher change a decision?

### At minimum driving time

A price $p$ supports the current edge of $L$. The reduced cost of a set is

$$
d_i(S;p)=c_i(S)-p|S|-\min_T \{c_i(T)-p|T|\}.
$$

The nonnegative reduced costs sum to $e_q+F(q)-L(q)$. For an exact plan, each period therefore uses a cheapest set for its count and spends at most the rounding slack. At the right endpoint of a price block every period must reach its largest tied count. Relax the global count constraint between these endpoints. In each period independently, traverse the allowed sets at successive quotas, charging a transition $S\to T$ the amount $\max(0,|T\setminus S|-1)$. The sum of these charges is at most the global withdrawals because the total number of additions equals withdrawals plus one.

Summing shortest path lengths gives **98**. If a period may never depart from the price, exclude all counts off its lower hull, even if the price can change. The corresponding sum is 109. Allowing a period to deviate lowers its bound by one in exactly eleven periods and by zero elsewhere. Thus for $h$ periods designated in advance,

$$
W\ \ge\ \max(98,109-h).
$$

Every value from $h=2$ through $11$ attains this bound, with at most two withdrawals a step and at most one departure from the common price per plan. There are exactly 47 departures along each path. The [price analysis](pricing.md#can-the-dispatcher-designate-the-periods-in-advance) rules out a single designated period. Our first two are `f16_e300_s11/1` and `f48_e60_s11/46`. Merely counting the sets of periods that can handle the 47 exceptions would miss the cost of moving between plans.

### At most one withdrawal and one extra minute per step

There is a second sharp frontier. With a budget of at most $w$ total withdrawals,

$$
E_{\min}(w)=\max\{6,\ 99-w,\ 175-2w\}\quad(w\ge75).
$$

No path exists for $w<75$. In particular, 24 extra minutes buy the same 76 withdrawals as 23. The last reduction needs 25. Here is how to prove all four inequalities without building the product of the 435 state spaces.

1. Charge each visit to a local set the fee $f_i(S)=\lfloor c_i(S)-R_i(|S|)\rfloor$. Since total driving time is integral, the sum of local fees is at most $\lfloor\sum_i c_i-L(q)\rfloor=e_q$. Keep only sets with fee zero or one.
2. A step adds at most two requests and removes at most one. Charge a local edge one unit if it adds two, or if it adds one and removes one. At most one period can incur the charge and the global step must then have a withdrawal. Ignore all other coupling. A shortest path from the empty set to any maximum set, with respective weights on charges and fees of $(0,1),(1,0),(1,1),(2,1)$, gives summed lower bounds **6, 74, 99, 175**. The six periods forcing a fee cannot traverse the zero-fee sets, so the bound of six also holds without the per-step time cap.
3. To attain 74, both `f16_e300_s11/4` (A) and `f32_e300_s11/9` (B) would have to pay zero edge charges. Their sets could only change one bit at a time. In A, every reachable set of size at least four has fee one. Once the supporting slope reaches 14, A must have at least four because its fourth marginal minute cost is 12 and total reduced cost is below two. At prices up to 14, B can have at most six because its seventh marginal cost is 17. B must therefore pass from seven to eight while A consumes the entire fee allowance. B's only zero-fee masks at seven and eight are 367 and 509. They differ in more than one bit. This rules out 74.

The [bounds program](extension/e9_bounds.py) constructs the layered relaxations, searches the local graphs and checks the two incompatible periods.

## E10. Attaining the bounds

The [path builder](extension/e10_paths.py) merges the local price blocks. A two-request jump can be split by temporarily adding a unit offer from the next price or withdrawing one from the preceding price. Ties make both directions available. For exact plans at fractional prices, a designated period can lend or absorb requests while the main jump occurs.

On the unit-cap frontier, minimise local excess plus withdrawals, breaking ties in each direction. Fifteen periods each offer a switch saving one withdrawal for one minute. One other switch saves two for two. Combining them gives every point from $(W,E)=(93,6)$ to $(76,23)$.

For $(75,25)$ it pays to **decrease a local count as the global count rises**. At quotas 516 through 519 the count in `f48_e300_s11/5` follows 6, 7, 8, 7. At 519 it loses one request just as `f32_e60_s11/72` takes two. The same withdrawal now serves both changes. The two extra minutes occur at quotas 517 and 518. A local path constrained to increase in every step would miss this exchange.

From this directory, use Python 3.11 or later with the standard library. The first three commands regenerate the tables. The last one selects an allocation from the saved paths without rerunning the search.

~~~sh
python extension/e8_commitments.py
python extension/e9_bounds.py
python extension/e10_paths.py
python extension/e10_paths.py 519 --rule single_75 > quota_519.csv
~~~

Rules are `exact_2` through `exact_11`, `single_75` through `single_93` and `nested`. Each output row is a nonempty period. Itinerary indices are zero-based in the corresponding [archived run index](results/stage2/contest_replay/all_runs.csv). Bit positions follow sorted request IDs in that period. The change table stores replacements as `period=mask`, including zero for an emptied period. Replaying them from the empty allocation reconstructs the path.
