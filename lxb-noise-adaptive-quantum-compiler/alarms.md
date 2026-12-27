# Where should the compiler spend its second bit?

A compiler has already generated routes using yesterday's hardware calibration. Gate errors remain fixed, but readout errors may have moved. The compiler can ask two questions of the form “is this wire's readout error below this threshold?” It must then return **one route** from the frozen pool. Which wire should it check first, and should the second location depend on the answer?

**Changing location usually helps more than refining the first reading.** Across 264 simulated program–map pairs, two alarms at locations chosen in advance reduce worst regret relative to an exact reading of the best single wire in 224 cases. Choosing the second location after the first answer improves on fixed locations in 101. On 38 instances, even a perfect reading of any one wire is worthless for worst regret, yet two alarms help.

![Complementary readings and the trade between mean success and worst regret](../reanalysis/figures/calibration.png)

*Left. Each point is a frozen pool. The horizontal gain compares no reading with the best exact single reading. The vertical gain compares that reading with two alarms at preselected locations. Filled points mark the 38 cases of strict complementarity. Right. Each point averages the same 264 pools. Labels 0, 1 and 2 count alarms. Two permits a branch-dependent second location. The vertical axis averages over uniformly permuted errors. The horizontal axis uses the worst regret over a continuous box.*

## Two different promises

The [earlier timing study](evaluation.md) asked how many candidates fit a scoring budget given a complete snapshot. Here we amortise preprocessing over repeated readout changes and constrain **information**. No hardware results or assumptions about the duration of a calibration experiment enter these calculations.

1. **Continuous box.** Each of 16 physical readout errors can independently take any value from 0.44% to 6.00%, the minimum and maximum in the supplied medium snapshot. For each vector, loss is the highest success probability in the frozen pool minus that of the returned circuit. Minimise the largest loss over the entire box. This allows many more bad wires at once than the original snapshot contained.
2. **Known histogram.** Keep all 16 error values and assign them uniformly without replacement to wire locations. Maximise the mean probability of an accepted output over all $16!$ labelled permutations, preserving ties. This is a second decision problem. It gives probability zero to many states allowed by the first.

Each problem uses the same 11 QASMBench programs as before. [E18](extension/e18_readout.py) draws 24 further historical maps using seeds 1345–1368, independently permuting the two-qubit and readout tables as in [E9](extension/e9_calibrations.py). For each program and historical map, run the original candidate generator with seed 7 and rank by its proxy. Now freeze all 5,819 generated candidates in their respective pools. Only readout can change. Each policy knows the program, pool and gate errors. The action space excludes generating fresh routes or randomising among candidates at deployment.

| Information | Worst regret, box policy | Mean success, box policy | Worst regret, histogram policy | Mean success, histogram policy |
|---|---:|---:|---:|---:|
| No reading | 11.0862 | 79.0687 | 11.6715 | 79.3212 |
| One threshold | 10.3660 | 79.2261 | 11.7690 | 79.6563 |
| Two thresholds on one wire | 10.3658 | 79.2363 | 11.7690 | 79.6563 |
| One precise reading | 10.3658 | 79.2363 | 11.7690 | 79.6563 |
| Two fixed locations | 9.5551 | 79.2576 | 11.9184 | 79.9253 |
| Two adaptive locations | **9.5097** | 79.3171 | 11.9354 | **79.9429** |

*Regret is in percentage points and success in percent. Each entry is the mean of 264 separate decision problems. The two-threshold rule can split each branch of the first threshold at a different level, giving up to four intervals. Fixed locations commit to an ordered pair before either answer, while the second threshold may depend on the first answer. Repeating a location is allowed. Both columns for a policy evaluate the same returned rule.*

Choosing the top proxy without further calculation gives mean worst regret 11.9634 points. Choosing the best circuit for the stale snapshot gives 11.9560. For the two-alarm adaptive policy the box guarantee costs 0.626 percentage points of mean success relative to the histogram policy. The histogram policy incurs an additional 2.426 points of mean worst regret. These differences depend on the choice of uncertainty model.

## A concrete pair of questions

On HS4, map 1363, any one precise reading still leaves worst regret 13.4146 points. Two fixed locations reduce it to 12.1725. The following policy reaches 11.8200.

| First alarm on wire 9 | Second alarm | Below the second threshold | At or above it |
|---|---|---:|---:|
| Below 2.170469% | Wire 5, 4.095597% | Rank 13 | Rank 15 |
| At or above 2.170469% | Wire 7, 4.369801% | Rank 13 | Rank 4 |

The wire indices begin at zero and ranks begin at one. Thresholds here are rounded for reading. [Full decisions and worst cases](results/extension/e19_leaves.csv) give the numerical limits. A single screening score that ranks wires by their individual benefit would see zero benefit for every wire on this instance.

## Compute probabilities once, then vary the readout

A bit-flip measurement with error $p$ is affine in $p$. Each physical output is measured once, so the acceptance probability $S_i$ of any fixed circuit is affine in each coordinate with the others held fixed. The difference $S_j-S_i$ shares this property. Its maximum on any rectangular cell occurs at a vertex, by moving one coordinate at a time to an endpoint. This also gives the supremum for half-open cells, by continuity.

[Pauli channel contraction](extension/pauli_score.py) leaves one open binary index per active readout wire. Each end of an index uses one of the two error limits. The resulting tensor holds the corner probabilities, with axes in increasing physical wire order. Linear interpolation along an axis gives the exact channel model at any intermediate error up to floating-point arithmetic. A program that ignores some measured outputs needs no axes for those bits.

The archive holds 832,928 corner probabilities. The initial greedy order would have required a largest intermediate of $2^{32}$ doubles on two routes. Whenever it exceeds $2^{22}$ entries we compare 12 greedy trials using their trial numbers as seeds. This changes the order for 56 routes and brings every planned intermediate within $2^{22}$ entries. This is a bound on individual tensors. Total process memory includes other operands. The maximum absolute difference at the historical snapshot is below $7\times10^{-16}$ against a scalar Pauli contraction on all routes and $3.5\times10^{-14}$ against the earlier complex network on the first and last of each pool.

If one circuit weakly dominates another at every full-box vertex, it does so throughout the box. Retain just the first representative of an exact tie. This leaves **2,175** candidates for the decision calculations. A circuit need not win at any vertex to be a good compromise, so we keep every undominated candidate.

## One wire is an interval problem

Normalise each error to $t=(p-0.0044)/0.0556$. For a proposed wire and a candidate $i$, let

$$
g_i(t)=\max_{j,v} \{S_j(t,v)-S_i(t,v)\},
$$

where $v$ ranges over vertices on the unmeasured wires. Each term is affine in $t$. The safe set $g_i(t)\le R$ is therefore an interval, possibly empty. For any proposed regret $R$, start at zero, choose the interval reaching farthest among those covering the current point, and continue. Replacing the first choice of any cover by this farthest one never shortens its reach. Repeating proves minimum cardinality.

Two intervals implement one alarm and four allow two successive alarms on the same wire. An unlimited number of intervals is equivalent to observing that wire precisely. A monotone $g_i$ gives a prefix or suffix, so two intervals suffice if every candidate's curve is monotone. Nonmonotonicity permits a useful interior interval, though it need not force one.

![Two cases where three routes are needed to use one precise reading](../reanalysis/figures/third_route.png)

*Dashed curves give the worst loss for the three selected ranks conditional on the reading. The solid curve is the lowest loss across all routes. The horizontal rule marks the optimal guarantee. The selected intervals only have to stay below that rule. They need not track the pointwise optimum.*

Across 3,115 active wire choices, 750 contain a route with an interior minimum detected by the one-sided slopes. Just eight improve by more than $10^{-8}$ in probability when a precise reading replaces a single bit at that wire. After optimising the wire itself, **two** of the 264 problems still improve.

| Program and map | Best binary location | Best precise location | Ranks from low to high | Worst regret, one bit → precise |
|---|---:|---:|---|---:|
| Toffoli, 1354 | 6 | 6 | 1, 10, 6 | 11.7543 → 11.7232 |
| SAT, 1363 | 7 | 11 | 1, 2, 3 | 2.2095 → 2.1866 |

For Toffoli the switches on wire 6 are near 2.044688% and 2.782793%. For SAT they are near 1.419111% and 5.303489% on wire 11. In all 264 cases two questions about one wire attain the value of its best precise measurement. The table is a finite finding. More than three intervals can be needed for other families of affine scores.

## A direct test of diminishing returns

Let $R(S)$ denote the smallest worst regret if the precise readings of all wires in a set $S$ are known before choosing a route. Define the gain $G(S)=R(\varnothing)-R(S)$. The 38 complementary cases disprove diminishing returns for this gain function on the specified models.

For each wire $r$, exhibit just one reading $t_r$ such that

$$
\min_i\max_{v,j}\{S_j(t_r,v)-S_i(t_r,v)\}=R(\varnothing).
$$

The reading is fixed before choosing the route, and the completion $v$ of the unobserved wires can depend on the choice. This proves that even a perfect reading cannot reduce worst regret. For a pair, the policy using one alarm per wire is available to a decision maker who knows both readings exactly. A strict improvement with the alarms therefore proves $G(\{r,s\})>G(\{r\})+G(\{s\})=0$.

[E21](extension/e21_complements.py) tests only the two endpoints and the midpoint for the required adverse readings. [All 38 witnesses](results/extension/e21_complements.csv) work with those three choices. In 37, endpoints alone suffice. For each wire take the upper endpoint if its bit is set in `high`, the midpoint if set in `middle` and the lower endpoint otherwise. Each bit specifies a separate one-wire test. There is no requirement that the same completion be worst for all actions.

For HS4 on map 1351, no single reading can reduce the loss from 11.7319 percentage points, while wires 6 and 15 reduce it to at most 10.3395. Over the 38 cases, the certified pair gains range from 0.0544 to 1.3924 points. This comparison uses the full continuous box and deterministic policies. The histogram objective is different.

## Two wires give a search over strips

For a root wire $r$ and second wire $s$, hold all other coordinates at a vertex. Each regret inequality on these two axes is bilinear. Store its four endpoints. A second inequality with larger values at all four corners implies the first everywhere, so only undominated rows are needed.

Consider a low first answer, $0\le t_r\le u$. On the second wire the safe interval of route $i$ must satisfy all inequalities at **both** $t_r=0$ and $t_r=u$. One more alarm suffices if the farthest safe prefix reaches the earliest safe suffix. As $u$ grows this test can only get harder. Let $L_{rs}$ be the maximum low strip width that passes. Define $H_{rs}$ from the high end. For $s=r$ use the two-interval cover directly. A proposed risk is feasible if

$$
\begin{aligned}
\max_{r,s}\{L_{rs}+H_{rs}\}&\ge 1 &&\text{for fixed locations},\\
\max_r\{\max_s L_{rs}+\max_s H_{rs}\}&\ge 1 &&\text{for adaptive locations}.
\end{aligned}
$$

The sum condition means the first threshold can be placed where the two strips meet. The two maximisations inside the second line allow different locations in the two branches. [E19](extension/e19_alarms.py) bisects the strip widths and then the risk. The search uses a grid step of $2^{-34}$ for the root threshold and risk. The second threshold comes from the interval endpoints.

In exact arithmetic a grid for the first threshold costs at most one grid step in risk. Moving that threshold to the nearest grid point changes a branch only in the intervening strip. Its old action is safe at the old boundary, and the slope of a difference of probabilities in one normalised coordinate has magnitude at most two. Rounding risk upwards adds at most another step. We use double precision, re-evaluate every leaf on its own vertices and count differences above $10^{-8}$ as improvements. The largest difference between the reported bound and a policy's realised worst loss is below $5.9\times10^{-11}$. The calculation is numerical and does not use directed interval arithmetic.

## Average over every permutation without drawing any

[E20](extension/e20_permutations.py) converts the corner values to coefficients $c_T$ of the multilinear polynomial $\sum_T c_T\prod_{u\in T}t_u$ by successive differences along each binary axis. Suppose two distinct locations reveal two specific labels with values $x,y$. The remaining 14 labels are uniformly permuted. For $k$ unobserved distinct coordinates the expected product is

$$
m_k=\frac{e_k(\text{remaining labels})}{\binom{14}{k}},
$$

where $e_k$ is the elementary symmetric polynomial. Each monomial contributes this mean times the values of the observed locations it contains. Summing coefficients by degree and by membership of the two queried locations gives the whole conditional table. Equal numerical values are distinct labels for averaging. Thresholds cannot split a tie.

An ordered pair of distinct labels has probability $1/(16\cdot15)$. When the same wire is queried twice the label repeats, so use the corresponding one-wire marginal. Two-dimensional prefix sums now price every rectangle of labels. Choose the route with the largest probability-weighted contribution in each leaf, maximise over second thresholds within each branch, then compare locations and first thresholds. We include all 16 locations. Even a wire absent from the circuit can convey information through sampling without replacement.

The histogram calculation covers every permutation by summation, up to numerical precision. Cut points use the midpoint of adjacent distinct values. At a tie within $10^{-13}$ in a leaf's contribution the rule minimises worst regret there. This also completes the policy on zero-mass cells for the box comparison. Other extensions away from the observed values can have different worst-case performance.

For this mean objective two preselected locations improve on one precise location in 254 cases. Choosing the second adaptively adds more than $10^{-8}$ in 221. A precise single reading improves on the best single alarm by more than that tolerance in only 11, with maximum improvement below $10^{-7}$. The mean effect of a second location is much larger. As with the box, these are comparisons on frozen simulated programs.

## An unreliable alarm

For 224 of these policies, preserving the selected route when one binary reply may be wrong requires exactly five questions. The [comparison theorem and command-line procedure](../reanalysis/reliable_answers.md) give both the questioning rule and its lower bound. The readings must remain fixed during the questions.

What if the compiler can substitute any route meeting the loss limit? With only one guaranteed truthful reply, two comparisons improve on a constant route in ten cases. Three comparisons and up to two errors help in none. A [general counting argument and a continuous calculation](../reanalysis/one_truth.md) explain the difference. With a fixed error allowance the same study gives the exact number of comparisons on each panel for every error budget. [Try a decision](extension/use_panel.py) · [All policies](results/extension/e23_trees.json)

## Files and execution

The routing and contraction stage uses the [original environment and public suite construction](evaluation.md). Run from this project with the package installed or its `src` directory on `PYTHONPATH`, the portfolio's `reanalysis` modules available, and `PYTHONHASHSEED=0` set before Python starts. Use the suite root containing `S2_qasmbench`.

```sh
python extension/e18_readout.py path/to/suites
python extension/e19_alarms.py
python extension/e20_permutations.py
python extension/e21_complements.py
```

The last three commands run directly on the committed corner tables with NumPy, pandas and Numba. We used Python 3.13.5, NumPy 2.3.2, pandas 2.3.1 and Numba 0.65.0 for the decision calculations.

- [Roster and peak sizes](results/extension/e18_roster.csv). Six compressed archives, [1345](results/extension/e18_1345.npz), [1349](results/extension/e18_1349.npz), [1353](results/extension/e18_1353.npz), [1357](results/extension/e18_1357.npz), [1361](results/extension/e18_1361.npz) and [1365](results/extension/e18_1365.npz), each hold four consecutive maps. Keys end in `_wires` and `_corners`. The leading axis follows the original proxy ranking.
- [Continuous results](results/extension/e19_alarms.csv) · [Per-wire resolution](results/extension/e19_resolution.csv) · [Bounds](results/extension/e19_policies.csv) · [Decisions and witnesses](results/extension/e19_leaves.csv). In a witness mask, bit $w$ selects the upper endpoint for wire $w$ if set, otherwise the lower endpoint. Use the leaf's own bounds for tested wires and zero to one elsewhere.
- [Permutation results](results/extension/e20_permutations.csv) · [Per-wire means](results/extension/e20_resolution.csv) · [Mean-optimal policies](results/extension/e20_leaves.csv). In both sets of leaves, intervals use normalised errors, include the lower endpoint and exclude the upper except at one. The columns `mean` and `worst` evaluate policies optimised for the histogram. Columns prefixed `robust_` evaluate those optimised for the box. All CSV scores use probabilities.
