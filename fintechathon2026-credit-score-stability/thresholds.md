# Keeping the same list over two score updates

[Next study](corridor.md) · How much of this frontier can be attained before the next batch is visible?

Keep each period’s top decile unchanged and aim to limit movements for accounts with stable status to one percentage point. If scores outside this stability group must stay fixed at their current values, the reference model incurs at least **14 exceptions** across the two periods. Relaxing that restriction puts a price on avoiding each exception. Membership in the stability group and membership in the top decile are separate conditions.

For the reference model, even knowing the second period in advance cannot reduce the 14 exceptions while keeping every ungated update fixed. Permitting changes to ungated scores changes the answer. An offline optimum can achieve 12 exceptions with two such changes, or ten exceptions with 40. Ten is the minimum over the two periods with unrestricted changes outside the gate. Counts alone do not measure how large those changes are.

[One-period inverse problem](extension/e5_exception_budget.py) · [Exchange curve](extension/e6_boundary_trade.py) · [Two-period algorithm](extension/e7_two_periods.py) · [Aggregate results](results/extension/e7_two_periods.csv)

## 1. How wide must a stability band be?

Use the previously examined historical batches (`legacy_final_previously_examined`), original scores and the original stable-flow gate `seven_05`. A **protected** row belongs to the top $\lceil0.1N\rceil$ by the current base scores and immutable ID tie break. A **gated** row is subject to the stability promise. These sets can overlap in any way. Maintain a separation $\delta=10^{-9}$ between protected and other scores. For threshold $t$, protected scores must lie in $[t+\delta,1]$ and the others in $[0,t]$.

Freeze ungated scores at their current base values. Their constraints restrict $t$ to $[L,H]$. In the absence of a lower or upper constraint use 0 or $1-\delta$, respectively. Sort previous scores for gated protected rows ascending in $A$ and for gated unprotected rows descending in $B$. Use zero-based indices and append sentinels 1 and 0.

**For a budget of $m$ exceptions**, first exempt $i$ of the smallest $A$ and $m-i$ of the largest $B$. These are the hardest rows on their respective sides. Exchanging any other exemptions for these cannot tighten the remaining constraints. A radius $r$ is feasible exactly when the threshold intervals intersect,

$$
\max(L,B_{m-i}-r)\le \min(H,A_i+r-\delta).
$$

Solving the pairwise inequalities gives the inverse curve over admissible splits

$$
r^*(m)=\min_i\max\left(0,L+\delta-A_i,\ B_{m-i}-H,\ \frac{B_{m-i}+\delta-A_i}{2}\right).
$$

Choose any point in the threshold intersection and project the scores into their allowed intervals. This attains the bound. The [published sample of the curve](results/extension/e5_radii.csv) omits individual score histories.

| Model, period | Rows | Gated updates | Minimum exceptions at 1 pp | Radius for zero exceptions |
|---|---:|---:|---:|---:|
| Reference, first | 2,907 | 576 | 12 | 19.9433 pp |
| Reference, second | 2,677 | 438 | 2 | 1.8265 pp |
| Strong S, first | 2,907 | 576 | 18 | 19.8183 pp |
| Strong S, second | 2,677 | 438 | 4 | 2.8700 pp |

Here the previous score is the result of the original sequential procedure, held fixed within the comparison. See [all five radii and the all-row variant](results/extension/e5_exceptions.csv). In the first reference batch expanding the radius to nearly 20 pp to cover every row would be a very different promise.

## 2. What does it cost to save another promise?

For a gated row, let $[l_i,h_i]$ be the previous score plus or minus the radius, clipped to $[0,1]$. For an ungated row this interval is the singleton containing its base score. At a fixed threshold, a protected row fails exactly when $t>h_i-\delta$, an unprotected row when $t<l_i$. Count failures in each group separately. The endpoint inequalities are strict, so there is always an optimal threshold at an endpoint or a domain boundary. Sorting the endpoints and sweeping them gives the full nondominated trade-off in $O(N\log N)$ time.

For the first reference batch and the 1 pp band, the [frontier](results/extension/e6_boundary_trade.csv) in (ungated edits, broken promises) is (0,12), (26,11), (38,10). The second batch remains at (0,2) for its fixed history. Allowing the **earlier** scores to change the second batch's starting point is a different decision.

## 3. When both batches are known

This section measures the value of foresight. In the data, each first-period update has at most one successor. Let $t_0,t_1$ be the two thresholds. Start from the unmodified pre-period score. The cost is $w_g$ per broken promise and $w_u$ per altered ungated update. Base rankings stay fixed in both periods. No decision uses default labels.

* At a fixed $t_0$, intersect each first-period rank interval with the interval that avoids a charge. If empty, pay the first charge and retain the whole rank interval. Otherwise retain the intersection.
* For a gated second row with retained parent interval $[l,h]$, a protected child can avoid its charge if $t_1\le h+r-\delta$. An unprotected child requires $t_1\ge l-r$. For an ungated child use its fixed base score instead.
* A voluntary parent edit can help a gated child. If the parent's charge is cheaper, charge that smaller amount at the first crossing and the difference at the crossing obtained with the whole parent rank interval. If the child still fails there, simply pay for the child. With one successor per parent, the choices are separable at these thresholds.
* Sweep the resulting weighted endpoints for $t_1$. To find the outer candidates, note that endpoints are constants or $t_0\pm(r-\delta)$. Their ordering can change only at an intersection or where a first-period interval becomes infeasible. Include both domain boundaries. A feasible choice on an open cell stays feasible in its closure since all zero-charge constraints are weak. This gives an exact finite search, with $O(N^2\log N)$ time and linear working memory.

The [implementation](extension/e7_two_periods.py) rounds base scores to integer multiples of $10^{-12}$ and uses integer boundaries throughout. The 1 pp radius spans $10^{10}$ ticks. Choosing a weight of 5,585 for one type of charge makes a single instance cost more than all 5,584 possible charges of the other type combined.

| Priority | Reference, exceptions / ungated edits | Strong S, exceptions / ungated edits |
|---|---:|---:|
| Keep ungated scores fixed first | 14 / 0 | 21 / 0 |
| One exception costs five edits | 12 / 2 | 20 / 4 |
| One exception costs ten edits | 12 / 2 | 17 / 21 |
| One exception costs twenty edits | 10 / 40 | 12 / 83 |
| Fewest exceptions first | 10 / 40 | 12 / 83 |

These are optima for the listed weights. An unsupported trade-off can be missed by weighting. The earlier [online comparison](README.md) found 11 exceptions for its sequential fewest-breaks rule. The joint value of ten uses future batch membership and the future gate. It is a benchmark for that objective only. Calibration, change magnitudes and the order inside the selected list are separate objectives.

## 4. What if the number of changes is a hard limit?

Pricing each exception can skip decisions that are necessary under an edit budget. The full two-period frontier for the historical reference model makes this explicit.

| Gated exceptions | Minimum ungated changes | Prices per exception selecting this pair |
|---:|---:|---|
| 14 | 0 | 0 to 1 |
| 13 | 1 | 1 only |
| 12 | 2 | 1 to 19 |
| 11 | 28 | None |
| 10 | 40 | 19 and above |

Minimise $U+\lambda E$ for edits $U$ and exceptions $E$. For $(E,U)=(11,28)$ to beat $(12,2)$ one needs $\lambda\ge26$. To beat $(10,40)$ one needs $\lambda\le12$. Yet with 28 edits, 11 is the smallest possible exception count. The historical curves contain seven such points across both models. [All historical budgets and prices](results/extension/e8_frontier.csv)

**Derivation.** Fix both thresholds. Count forced ungated edits $U$ and all gated exceptions $E$ when no additional parent score is changed. If an ungated parent in period one can be changed to prevent a gated child exception in period two, it trades exactly one edit for one exception. A gated parent cannot improve the count by breaking its own promise to save a child's. A parent already forced to move can range over its entire permitted rank interval at no extra charge. Each parent has at most one child here. If $C$ further exchanges are possible, all pairs $(E-j,U+j)$ for $0\le j\le C$ are available and all other choices are weakly dominated. For an exception budget $b$ the required edits are

$$
U+(E-b)_+\quad\text{when }E-C\le b.
$$

The same threshold events as in the weighted problem suffice. For any set of promises and unchanged scores one decides to retain, feasibility is a closed intersection of half-planes in $(t_0,t_1)$. The boundaries are horizontal, vertical or of slope one, with integer intercepts in ticks. Every nonempty region within the bounded threshold square has an integer vertex. At an equality, retaining an additional promise can only improve a feasible pair. The sweep tests first coordinates of these vertices and all useful second-coordinate lower endpoints.

**Development cohorts.** In a separate calculation, allocate the top-decile slots over the three scored folds by the same largest-remainder rule as the original guard. The first-period allocations are 214, 214 and 214. The second-period allocations are 210, 211 and 210. Combine the three frontiers by adding independent counts and retaining only nondominated sums. The development comparison uses 6,411 first-period and 6,308 second-period updates. Rows reserved for calibration have no model scores and do not enter these lists.

| Model | Historical points | Missed by all prices | Development points | Missed by all prices |
|---|---:|---:|---:|---:|
| Reference | 5 | 1 | 13 | 4 |
| Strong S | 10 | 6 | 31 | 16 |

A point obtainable at a single tied price counts as supported. At a development budget of 30 edits, the minimum numbers of exceptions are 23 and 32 respectively. These are hindsight results at fixed ranks. A smaller number of exceptions says nothing about the magnitudes of changes, default risk or the effects of lending decisions.

![Full historical and development edit frontiers. Hollow markers are unreachable by a linear price.](../reanalysis/figures/exception_curves.png)

[Complete algorithm](extension/e8_frontier.py) · [Public seven-account example](extension/e8_example.py) · [Three-fold combination](extension/e9_development.py) · [Development results](results/extension/e9_development.csv)

## Which price needs the fewest interventions?

Consider the Strong S development point with 30 exceptions and 38 edits. Its unique split across the three folds is (8, 1), (6, 37) and (16, 0), where each pair gives exceptions and edits. At the price 38/9, the strongest lower bound on edits is 251/9. **All three** fold decisions require an override at this price. At 5/3 only the second decision requires one, although the lower bound falls to 46/3. The optimal split itself stays fixed. At targets 27, 28 and 29 the minimum number of overrides similarly falls from two to one when the price is allowed to change.

An override here means a fold chooses a pair above its minimum priced cost. Exceptions count individual score updates. The [afterword](../reanalysis/common_prices.pdf#page=3) compares the two objectives. The [calculation](../reanalysis/common_prices.py) enumerates the splits of each nondominated total and tests all nonnegative intersections of local cost lines. It uses only the aggregate results, so no individual records are needed. The [output](../reanalysis/results/common_prices.csv) gives the strongest bound for each limit on the number of overrides.

## Inputs

The public example uses only synthetic scores. The historical analyses E5–E8 use a directory containing the original `predictions.parquet` and `edges.parquet`. The repository publishes aggregate counts and the [capacity guard](package/code/capacity_guard.py). Individual score histories are excluded. E9 accepts the separate paths to the development prediction and transition tables. From this project, with NumPy, pandas and a Parquet reader, run

```sh
python extension/e8_example.py
python extension/e5_exception_budget.py PATH_TO_TABLES
python extension/e6_boundary_trade.py PATH_TO_TABLES
python extension/e7_two_periods.py PATH_TO_TABLES
python extension/e8_frontier.py PATH_TO_TABLES
python extension/e9_development.py PATH_TO_PREDICTIONS PATH_TO_EDGES
```
