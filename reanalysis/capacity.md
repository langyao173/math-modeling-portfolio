# Can two product lines share a reserve?

A manufacturer chooses capacity in each of three years. With separate lines it commits each product's share today. A common line can wait for orders and allocate the year's production freely. What is that flexibility worth if the data tell us about demand for each product but never show a pair of demands together?

**The largest proportional saving need not occur at independence.** In the two-unit scenario the first increase in the price of separate lines puts the saving at 39.922%. Giving each pair of paths slightly more probability can therefore make flexibility *more* valuable. Once every pairing is allowed, the two designs have exactly the same minimum reserve.

[Offline calculator](results/reserve.html) · [Every shared plan](results/capacity_shared.csv) · [Separate lines](results/capacity_prices.csv) · [Risk of keeping the first plan](results/capacity_risk.csv)

Download the HTML file and open it locally. Enter a fraction or decimal, or step through adjacent intervals. The table gives the reserves for each year and the worst shortage probability if the original shared plan is kept. To see the first jump, start at $277/275$ with two units per dog and select **Next interval**.

![Reserve savings and the cost of pairing assumptions](figures/capacity.png)

*The left panel uses the complete step functions. On the right each point uses a plan chosen for the cap on the horizontal axis, then changes the pairing law while keeping that plan fixed. Lines on the right join selected points.*

## The decision and the samples

Use the [pet industry study](../apmcm2024-c-pet-industry/README.md) as an illustration. A unit per cat and $d$ units per dog are hypothetical production requirements. The scenarios use $d=1,2,4$. There is no carry-over, setup cost, lead time after orders, production loss from switching or price variation across years. The point forecasts are fully provisioned. The objective is to minimise the sum of three annual reserves above those levels. A failure means either product falls short in **any** of the three years. Require failure probability at most 0.10.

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

## When more uncertainty increases the return to sharing

Write $C_S$ and $C_D$ for the least total shared and dedicated reserves. Each is nondecreasing in $\kappa$. On an interval of constant $C_D$, the saving $1-C_S/C_D$ can only fall or stay the same. **It can increase only when the dedicated design gets more expensive.** This reduces the search for the largest saving to the first shared plan in each dedicated interval.

Let $h$ and $\ell$ be the larger and smaller probabilities of shortage on the two dedicated lines. The union has worst probability

$$
h+\min\{\ell,\ \kappa(1-h)\ell\}.
$$

Indeed, at most $\kappa(1-h)\ell$ of the smaller event can lie outside the larger one. Put as much of it there as possible, with constant density in each of the four blocks. The density in the opposite off-diagonal block is no higher because $h\ge\ell$. Both diagonal densities are at most one relative to independence. Zero-size blocks simply carry no mass. Thus a pair of omission counts with $h+\ell\le 0.1$ works throughout. For $h+\ell>0.1$ and $\ell>0$ it works through $(0.1-h)/[(1-h)\ell]$ if that bound reaches one. A marginal probability above 0.1 always rules a plan out.

| Units per dog | Distinct shared totals | Dedicated totals | Saving at independence | Largest saving | All caps attaining it |
|---:|---:|---:|---:|---:|---|
| 1 | 788 | 2 | 36.87851% | 38.08393% | $8033/7865 < \kappa \le 3601/3525$ |
| 2 | 1,198 | 3 | 39.47925% | 39.92186% | $277/275 < \kappa \le 10058/9985$ |
| 4 | 708 | 2 | 33.61867% | 33.61867% | $1 \le \kappa \le 2891/2890$ |

Across the three scales the shared optimum has 2,694 price intervals. Splitting wherever either design changes gives 2,697 intervals. Each includes its upper endpoint. The first includes one. The optimal reserve vector need not be unique. One vector per total is supplied in [the shared table](results/capacity_shared.csv). In [the dedicated table](results/capacity_prices.csv), `through` gives the last cap attaining the best relative saving in that row.

![A close view of both increases and the risk of keeping the first plan](figures/near_independence.png)

*Two units per dog. Left, both designs are reoptimised. Solid points give the value at a jump and open points give the right limit. Right, the production plan stays fixed at the optimum for independent pairs. The [85 linear pieces](results/capacity_risk.csv) across the three scenarios use probability $(\mathrm{intercept}+\kappa\,\mathrm{slope})/35456$.*

With two units per dog the first dedicated plan can omit 11 rising and eight falling paths. At $277/275$ it still works. Just above this cap the least costly plan can omit 13 and seven. Separate reserves rise from 146.476181 to 147.891008 million while the shared reserve stays at 88.850172 million. The saving jumps from 39.34156% to 39.92186%. Above $8033/7865$ the best omissions change to ten and eight. The saving rises again, from 39.66223% to 39.90775%. The two peaks differ by just 0.01411 percentage points.

### How long can we keep the initial plan?

For a fixed plan let $B$ be its set of shortage pairs. Write $N=nm$ and let $D(\kappa)$ be the maximum of $NP(B)$ over complete probability tables. If $U$ is the independent table and $\kappa>1$, put

$$
P=\kappa U-(\kappa-1)Q.
$$

The marginal conditions are the same for $P$ and $Q$. The new cap on $Q$ is $\kappa/(\kappa-1)$, so for $1<\kappa\le128/127$ it imposes no restriction. In this range the worst pairing is found by asking how *little* mass a table can put on $B$.

In the two-unit case the initial plan has 3,545 bad cells, including a rectangle of 276 rows by six columns. Those rows and columns must meet in mass at least $276m+6n-N=1534$ in scaled units. A maximum flow on the good cells attains the complementary mass $N-1534$. Thus

$$
D(\kappa)=3545\kappa-1534(\kappa-1)=1534+2011\kappa
$$

on this first segment, including independence by continuity. Solving $D(\kappa)\le3545.6$ gives the exact first switch $10058/10055$. A rise of only 0.030% in the probability cap is enough to cross it. If nothing is changed, worst failure reaches 12.692% at two and 20.324% under unrestricted pairing.

## Why unrestricted pairing removes every saving

Scale all probability masses by $nm$. Join $i$ to $j$ when some coordinate of $a_i+b_j$ exceeds $r$. Through this graph of bad pairs send up to $m$ per row, $n$ per column and $\kappa$ per edge. A minimum cut has value

$$
F_\kappa(r)=\min_{I,J} \{m|I|+n|J|+\kappa e(I,J)\},
$$

where $e$ counts bad edges left after deleting the specified rows and columns. Source-side columns and sink-side rows cost their respective marginal capacities. Only bad edges crossing between undeleted vertices incur the cell cost.

With unrestricted dependence a partial flow can always be completed using the remaining row and column masses. We can treat bad edges as having infinite capacity. If failure is at most 10%, a cut costing at most $nm/10$ leaves a rectangle with **no** bad edges. For every year, pick the largest remaining error in each group separately. Those two maxima occur together somewhere on that rectangle, so their sum cannot exceed the shared reserve for that year. Both maxima are positive for the retained sample sizes here. The separate plan fails only on deleted rows or columns and costs no more. Conversely a shared line can run any separate plan. This argument works for any number of years when retained maxima are nonnegative or when the decision is expressed in total capacities.

## Exactly when is a flow through shortage pairs enough?

The test $F_\kappa\le N/10$ is always sufficient, since any full table restricted to bad cells is a partial flow. It can reject a feasible design if a large partial flow cannot be completed. Here are the precise limits of this shortcut.

**Any finite sample sizes.** For a failure budget $0<\delta\le 1/2$ the shortcut gives the correct decision for every shortage event whenever $\kappa\ge1/(1-\delta)$. To see this, take a partial flow $x$ in probability units. For row and column sets $X,Y$ of marginal probabilities $a,b$, the cut conditions for completing the unassigned mass are

$$
x(X,Y)\le c_\kappa(a,b)=a+b-1+\kappa(1-a)(1-b).
$$

Indeed the remaining mass forced through the complementary rectangle must fit its remaining cell capacities. This is the full list of source–sink cuts in the residual transportation problem. If $\min(a,b)\le 1-1/\kappa$, the smaller marginal already bounds $x(X,Y)$ by $c_\kappa$. Otherwise $c_\kappa>1-1/\kappa\ge\delta$. There are finitely many rectangles. Any partial violation can therefore be trimmed to mass just above $\delta$ and completed.

This bound is sharp across all finite dimensions. For $1<\kappa<1/(1-\delta)$ consider a single bad rectangle, starting at $a=\delta$ and $b=1/\kappa$. Then $\kappa ab=\delta$ and $c_\kappa<\delta$ because $a+b>1$. Increase $a$ slightly and choose nearby rational sizes. Now $\min(a,b,\kappa ab)>\delta$ is attainable by a partial flow uniform on the rectangle, while every completed table has mass at most $c_\kappa<\delta$ there. The rational sizes give finite uniform samples. At $\kappa=1$ simply count the bad cells.

### A sharp answer for 277 by 128

**For these dimensions the two tests can give different 90% service decisions for some binary shortage event if and only if**

$$
\frac{17728}{17725}<\kappa\le\frac{17068}{15405}.
$$

Use scaled masses with $T=N/10=3545.6$. At or below the lower endpoint, at most 3,545 bad cells imply $F_\kappa\le3545\kappa\le T$. Any larger count already fails at independence.

**Five examples cover every interior point and the upper endpoint.** Make the first 27 rows bad in the first $128-j$ columns. Make one additional row bad in its first $e$ columns. These events are possible with one year of additive demands. Assign the row values $128-j,e,0$ to the respective groups, set the column values to $0,-1,\ldots,-127$ and require the sum to be at most zero.

On each listed interval the first 27 rows can each send $\min(128,(128-j)\kappa)$ through bad cells. The extra row sends $e\kappa$ and no column reaches 277. A complete table can send at most $27(128)-277j+250j\kappa$ through the large rectangle by the residual cut, plus at most $e\kappa$ through the extra row. The left endpoint solves the partial-flow equality. The right endpoint solves the complete-table bound at equality.

| $j$ | $e$ | Excluded lower endpoint | Included upper endpoint |
|---:|---:|---:|---:|
| 1 | 116 | 17728/17725 | 611/610 |
| 1 | 111 | 4432/4425 | 1833/1805 |
| 2 | 90 | 4432/4365 | 1609/1475 |
| 10 | 83 | 17728/16345 | 4766/4305 |
| 12 | 81 | 448/405 | 17068/15405 |

The [five intervals](results/capacity_windows.csv) overlap. Each has $F_\kappa>T$ and $D(\kappa)\le T$ throughout.

**Why no other event can extend the upper endpoint.** Write $K=17068/15405$ and fix $\kappa>K$. Work with a partial bad flow of mass $T+\epsilon$ for sufficiently small $\epsilon>0$, whenever $F_\kappa>T$.

1. If $a+b\le1$ the cell caps alone suffice since $c_\kappa-\kappa ab=(\kappa-1)(1-a-b)\ge0$. If $\min(a,b)\le1-1/\kappa$ the marginal bound suffices.
2. The only remaining rectangles that could violate the residual condition have 27 rows and $128-j$ columns with $1\le j\le12$. Indeed, put $u=\min(a,b)$. For $28/277\le u\le1/2$ the bound increases with the larger side and is at least $\kappa u(1-u)>0.1$. If $u>1/2$ then $c_\kappa\ge ab>1/4$. Between $1-1/K$ and $28/277$ the only possible smaller marginal is $27/277$. The larger side must exceed $250/277$. Taking all columns gives the row bound. The [short calculation](completion.py) also enumerates all possible rectangle sizes.
3. Therefore a violation requires $\kappa<277/250$ and a set $X$ of 27 rows. Write $L=27(128)-12(277-250\kappa)$. All problematic rectangles have scaled limit at least $L$. The flow outside $X$ exceeds $T-27(128)=89.6$. Since $80\kappa<89.6$, at least 81 distinct bad cells lie outside $X$.
4. Replace the exterior flow by $\kappa$ on any 81 such cells. Trim the interior to $T+\epsilon-81\kappa$. This is possible because the old interior exceeded $L$, and $L+81\kappa>T$ holds precisely above $K$ in this range. Every exterior row now carries at most $81\kappa<128$ and every column at most $(27+81)\kappa<277$. Any different 27 rows carry at most $26(128)+81\kappa<L$. Thus **every** residual cut passes at once. A completed violation exists.

### What changes in the production decision?

![Extra capacity chosen when only shortage pairs are counted](figures/excess_reserve.png)

*The width of each bar is the full interval over which the shortcut selects a costlier plan. The horizontal scale shows the percentage increase over the independent cap. The height is the extra reserve in thousands of scenario units. One unit per dog gives zero throughout.*

Reoptimising all three scenarios with the shortcut leaves the same ordered list of 2,694 stored plans but moves 29 upper endpoints earlier. The [differences](results/capacity_excess.csv) occupy 16 disjoint intervals with two units per dog and 13 with four. The largest excess of 33,230.21 units occurs for $10803/10775<\kappa\le5029/5015$ in the two-unit case.

The error changes which of the two local peaks ranks first. Just above $277/275$ the shortcut gives a reserve of 88.871647 million and a saving of 39.90734%. That falls just below the second peak of 39.90775%. Completing both marginals reduces the first reserve by 21,475.03 units. This puts the first peak at 39.92186%, above the second. The comparison holds the dedicated prices fixed at their exact optima throughout.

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

### Selected prices and the last saving

The [single-cap solver](capacity.py) uses integer comparisons at independence and at the selected caps from two upwards.

1. For a marginal sample, enumerate the first two thresholds among its largest $\lfloor n/10\rfloor+1$ values per coordinate. The necessary third coordinate is an order statistic of the surviving paths for each omission allowance. Combine the two marginal optima under the joint failure budget.
2. For the common line only observed coordinate sums matter. Each annual threshold must cover at least 90% under independence. Tighten that lower bound separately for each year under the design cap.
3. Bisect rectangles of first- and second-year thresholds. A cheaper plan must leave the third year at most the incumbent total minus one integer unit and both lower endpoints. Test this optimistic third coordinate with both upper endpoints. Infeasibility discards the whole rectangle. At a single pair of thresholds find the cheapest feasible third coordinate by bisection.
4. For a rational cap multiply the network by its denominator. A residual cut checks the attained flow value. The search makes no discretisation of probabilities beyond clearing denominators, and no proportional scaling assumption across years.

### Every real cap from 1 to 128

The [full solver](dependence.py) groups identical row and column patterns. Averaging uniformly within a block preserves marginals, the cell limit and the event probability. For $\kappa=p/q$ scale the table by $Nq$. Each ungrouped row supplies $mq$, each column needs $nq$ and each cell can carry $p$. Give every good cell cost $g_{ij}=1$ and every bad cell cost zero. Minimise the cost of sending **all** mass. For any row and column prices $u_i,v_j$, the scaled worst shortage has an upper bound

$$
D(\kappa)\le N + m\sum_i u_i - n\sum_j v_j
     + \kappa\sum_{ij}(v_j-u_i-g_{ij})_+ .
$$

Subtract the cost of a full table from $N$, insert the two marginal equalities, and use the cell caps for positive coefficients. The solver sends flow on arcs of zero reduced cost, raising the prices of unreachable vertices by one when the sink is cut off. Integral costs preserve nonnegative residual reduced costs. At termination the line is tight. The stored calculation checks equality using integers.

- **One fixed plan.** The optimal value is a nondecreasing concave function of the cap. Intersect two tight upper lines and solve again there. Equality gives the two adjacent pieces by concavity. A lower value supplies an intermediate line. Repeat to obtain every segment for the original plan.
- **The last cap a plan can handle.** Intersect the current tight line with $T$. At that intersection the plan is still feasible. If the true value is lower, advance again. Stop at equality or at 128. A flat segment at $T$ is impossible since concavity would keep the value there through 128 and the unrestricted maximum is integral.
- **All optimal totals.** Start with the top $\lfloor N/10\rfloor+1$ sums in each year, retaining distinct values. Order boxes of triples by the sum at their lower corner. A box can extend the range already covered only if its upper corner can. Discard it otherwise. Split the widest side in reserve units until a single triple is reached. Extend its interval by the preceding calculation, merging equal prices. The next unsettled triple cannot cost less. The same search under the shortcut stops each transport solve after its initial zero-cost phase.

Run the following from the repository root. The calculations used Python 3.13.5, NumPy 2.3.2, pandas 2.3.1, SciPy 1.15.3 and Numba 0.65.0. The [calculator builder](reserve_tool.py) uses only the standard library and the result tables.

~~~sh
python reanalysis/capacity.py
python reanalysis/dependence.py
python reanalysis/completion.py
python reanalysis/reserve_tool.py
~~~
