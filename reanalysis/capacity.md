# Can two product lines share a reserve?

A manufacturer chooses capacity in each of three years. With separate lines it commits each product's share today. A common line can wait for orders and allocate the year's production freely. What is that flexibility worth if the data tell us about demand for each product but never show a pair of demands together?

**With unrestricted dependence the two designs have exactly the same minimum reserve.** With even a weak bound on the probability of each pair, a common line can save capacity. The last bound that permits any saving can be calculated exactly. It varies nonmonotonically with the relative size of the two products.

![Reserve savings and the cost of pairing assumptions](figures/capacity.png)

*Points are full optimisations at the indicated bounds. Lines are visual guides. The right panel takes each selected plan and changes only the coupling between the two samples. At the left endpoint its failure rate can rise from 9.998% to 20.324%.*

## The decision and the samples

Use the [pet industry study](../apmcm2024-c-pet-industry) as an illustration. A unit per cat and $d$ units per dog are hypothetical production requirements. The scenarios use $d=1,2,4$. There is no carry-over, setup cost, lead time after orders, production loss from switching or price variation across years. The point forecasts are fully provisioned. The objective is to minimise the sum of three annual reserves above those levels. A failure means either product falls short in **any** of the three years. Require failure probability at most 0.10.

- [Forecasts from the 2025 origin](results/capacity_forecasts.csv) use the five-year trend shrunk towards the last observation. The starting populations are 72.89 and 53.43 million. For 2026–28 the forecasts in millions are 75.156, 77.422, 79.688 for cats and 53.299, 53.167, 53.036 for dogs. The CSV retains the paper's unit of ten thousand animals.
- Use the [short-history calculation](trend.py) on the same 1,088 M4 annual demographic series. Both species show a smaller absolute slope in the last four intervals than in the prior two, with the same sign in the two windows. Match this pattern, then split by direction. The recent four-interval slope is positive for cats and negative for dogs.
- Reuse the five folds from seed 20261227. For a held series, fit a common drift fraction in the slowing group on three other folds by minimum mean absolute percentage error. The next fold is set aside as in the forecast study. Fit the China illustration on the full slowing group. Take signed errors (observed minus forecast) divided by the last level, round to six decimal places in parts per million to remove numerical noise and then round upwards to whole parts per million.
- Multiply the 277 rising paths by the cat starting level and the 128 falling paths by the dog starting level and by $d$. Preserve all three coordinates and all tail observations of each path. [Series IDs, folds and errors](results/capacity_paths.csv) identify the two uniform samples. These are reference-class stresses. The 90% target describes this empirical model. There is no estimated joint pet-demand law or out-of-sample coverage claim for China.

Let $a_i,b_j$ be these signed error vectors. A feasible pairing has row masses $1/n$, column masses $1/m$ and cell probabilities at most $\kappa/(nm)$, with $n=277$ and $m=128$. The endpoints $\kappa=1,128$ give independence and unrestricted dependence. The intermediate bound limits the concentration of an individual pairing. It places no order on the correlation coefficient.

## How much reserve?

For separate lines, vectors $u,v$ suffice on a pair if $a_i\le u$ and $b_j\le v$ coordinatewise. For a common line we need only $a_i+b_j\le r$. In all cases service must hold for every allowed distribution. The annual shape is free. All figures below are millions of additional units summed over years, with $d=2$.

| Pair cap | Separate | Shared | Saving | Worst failure if the bound is removed |
|---:|---:|---:|---:|---:|
| 1 | 146.476 | 88.648 | 39.48% | 20.32% |
| 2 | 148.495 | 98.425 | 33.72% | 19.18% |
| 5 | 148.495 | 111.286 | 25.06% | 16.36% |
| 16 | 148.495 | 137.303 | 7.54% | 11.78% |
| 32 | 148.495 | 143.794 | 3.17% | 11.30% |
| 128 | 148.495 | 148.495 | 0 | 9.86% |

For example, under independence reserve 26.423, 28.919 and 33.307 million units. Raising the cap to two changes the plan to 26.689, 31.400 and 40.336. Most of the increase goes to year three. Use the [integer decisions](results/capacity.csv) for exact thresholds. Divide capacity columns by $10^8$ to get millions. The column `independent_bad` counts failing pairs, `unrestricted_bad` measures worst mass in units of $1/(nm)$, and the numerator and denominator give worst failure under the design bound.

## Why unrestricted pairing removes every saving

Scale all probability masses by $nm$. Join $i$ to $j$ when some coordinate of $a_i+b_j$ exceeds $r$. Through this graph of bad pairs send up to $m$ per row, $n$ per column and $\kappa$ per edge. A minimum cut has value

$$
F_\kappa(r)=\min_{I,J} \{m|I|+n|J|+\kappa e(I,J)\},
$$

where $e$ counts bad edges left after deleting the specified rows and columns. Source-side columns and sink-side rows cost their respective marginal capacities. Only bad edges crossing between undeleted vertices incur the cell cost.

With unrestricted dependence a partial flow can always be completed using the remaining row and column masses. We can treat bad edges as having infinite capacity. If failure is at most 10%, a cut costing at most $nm/10$ leaves a rectangle with **no** bad edges. For every year, pick the largest remaining error in each group separately. Those two maxima occur together somewhere on that rectangle, so their sum cannot exceed the shared reserve for that year. Both maxima are positive for the retained sample sizes here. The separate plan fails only on deleted rows or columns and costs no more. Conversely a shared line can run any separate plan. This argument works for any number of years when retained maxima are nonnegative or when the decision is expressed in total capacities.

## Why a cell limit requires an extra argument

Maximising flow through bad cells alone ignores the need to finish a full probability table. For $\kappa\ge2$, the 10% feasibility test is still **exactly** $F_\kappa(r)\le nm/10$.

Return to probability units. Any partial table $x$ of mass at most $1/2$ satisfying the row, column and cell upper bounds can be completed. To see this, subtract the assigned masses from all three sets of bounds. For arbitrary row and column sets $A,B$ of relative sizes $s,t$, the residual network cuts require

$$
x(A^c,B^c)\le 1-s-t+\kappa st.
$$

If $s\ge1/\kappa$, the right side is at least $1-s$ and the row bound suffices. Exchange the roles for $t$. If both are smaller, the right side is at least $1-1/\kappa\ge1/2$. All cuts therefore pass. When the bad flow exceeds 10%, keep a subflow with mass above 10% and at most one half, then complete it. For a feasible plan the whole maximum bad flow is completable. At independence just count the bad cells.

For separate lines let $\alpha,\beta$ be the omitted fractions. At independence failure is $\alpha+\beta-\alpha\beta$. For $\kappa\ge2$ and both fractions at most 0.10, the worst case is $\alpha+\beta$. Put zero mass on the intersection, distribute each omitted group's mass uniformly over the opposite retained group and fill the remaining block uniformly. The two off-diagonal densities relative to independence are at most $1/0.9$.

## The last strictly cheaper plan

| Units per dog | Last cap with savings | Deleted rows | Deleted columns | Bad cells left | Shared | Separate |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 993/10 | 11 | 7 | 2 | 105.426695 | 106.407138 |
| 2 | 2168/35 | 7 | 8 | 7 | 147.582338 | 148.495234 |
| 4 | 1213/10 | 2 | 11 | 2 | 220.574715 | 221.303178 |

A plan cheaper than the unrestricted optimum cannot leave a clean rectangle at an affordable deletion cost. Thus the last feasible cap for a cheaper plan is one of the finite ratios

$$
\frac{nm-10(m i+n j)}{10e}, \qquad e\ge1.
$$

For two units per dog, seven surviving cells use exactly the remaining allowance after deleting seven rows and eight columns. Search all candidate ratios in $[2,128]$ by bisection. At the next possible ratio the unrestricted price is already necessary. The [boundary table](results/capacity_switch.csv) supplies both solutions and the cut counts. Since the shared price at two is below the separate price even at independence for every scale, the saving also holds throughout $[1,2]$ by monotonicity of the two prices.

## Computation

Run `python reanalysis/capacity.py` from the repository root with NumPy, pandas and SciPy. The [solver](capacity.py) uses integer comparisons throughout the reserve search.

1. For a marginal sample, enumerate the first two thresholds among its largest $\lfloor n/10\rfloor+1$ values per coordinate. The necessary third coordinate is an order statistic of the surviving paths for each omission allowance. Combine the two marginal optima under the joint failure budget.
2. For the common line only observed coordinate sums matter. Each annual threshold must cover at least 90% under independence. Tighten that lower bound separately for each year under the design cap.
3. Bisect rectangles of first- and second-year thresholds. A cheaper plan must leave the third year at most the incumbent total minus one integer unit and both lower endpoints. Test this optimistic third coordinate with both upper endpoints. Infeasibility discards the whole rectangle. At a single pair of thresholds find the cheapest feasible third coordinate by bisection.
4. For a rational cap multiply the network by its denominator. A residual cut checks the attained flow value. The search makes no discretisation of probabilities beyond clearing denominators, and no proportional scaling assumption across years.
