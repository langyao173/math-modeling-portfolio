# Keeping the same list over two score updates

Keep each period’s top decile unchanged and aim to limit movements for accounts with stable status to one percentage point. If scores outside this stability group must stay fixed at their current values, the reference model incurs at least **14 exceptions** across the two periods. Relaxing that restriction puts a price on avoiding each exception. Membership in the stability group and membership in the top decile are separate conditions.

For the reference model, even knowing the second period in advance cannot reduce the 14 exceptions while keeping every ungated update fixed. Permitting changes to ungated scores changes the answer. An offline optimum can achieve 12 exceptions with two such changes, or ten exceptions with 40. Ten is the minimum over the two periods with unrestricted changes outside the gate. Counts alone do not measure how large those changes are.

[One-period inverse problem](extension/e5_exception_budget.py) · [Exchange curve](extension/e6_boundary_trade.py) · [Two-period algorithm](extension/e7_two_periods.py) · [Aggregate results](results/extension/e7_two_periods.csv)

## 1. How wide must a stability band be?

Use the development batches, original scores and the original stable-flow gate `seven_05`. A **protected** row belongs to the top $\lceil0.1N\rceil$ by the current base scores and immutable ID tie break. A **gated** row is subject to the stability promise. These sets can overlap in any way. Maintain a separation $\delta=10^{-9}$ between protected and other scores. For threshold $t$, protected scores must lie in $[t+\delta,1]$ and the others in $[0,t]$.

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

## Inputs

Each script takes a directory containing the original `predictions.parquet` and `edges.parquet`. The repository publishes aggregate counts and the [capacity guard](package/code/capacity_guard.py). Individual score histories are excluded. From this project, with NumPy, pandas and a Parquet reader, run

```sh
python extension/e5_exception_budget.py PATH_TO_TABLES
python extension/e6_boundary_trade.py PATH_TO_TABLES
python extension/e7_two_periods.py PATH_TO_TABLES
```
