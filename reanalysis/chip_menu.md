# One question for thermal design

[Microchannel cooling](../apmcm2026-b-chip-microchannel/README.md) · [Polynomial model and archive](microchannel.md) · [Calculation](chip_menu.py) · [Menus, exact intervals and supporting surfaces](results/chip_menu.json)

A buyer assigns at least 10% weight to each of thermal resistance, pressure drop and temperature nonuniformity. How few geometries can a supplier offer so the buyer always comes within 0.05 of the best weighted score among 891 archived designs?

**Three are necessary even with full preference information. Three suffice if the supplier asks only for the thermal weight.** On a form with a tick every five percentage points, the supplier can also use one width ratio. Ask the buyer to choose the nearest tick from 10% through 80%. Assign either tick in a tie.

| Report | Archive row | Width ratio | Depth ratio | Pin rows |
|---|---:|---:|---:|---:|
| 10% through 55% | 312 | 0.2225 | 4.500 | 4 |
| 60% | 91 | 0.2225 | 3.225 | 4 |
| 65% through 80% | 558 | 0.2225 | 3.350 | 10 |

The row numbers start at zero. At 60%, all true thermal weights from 57.5% through 62.5% are possible. Row 91 covers that entire interval, even if the buyer directs all remaining discretionary weight to either of the other responses.

## If a comparison can be wrong

Holding the report fixed, any of the four robust menus below can also tolerate one incorrect binary reply in five adaptive comparisons. The four-design rules need nine comparisons if all questions must be scheduled in advance. [Proof and interactive questions](reliable_answers.md)

## Why the number of ticks matters

![Three robust intervals and the cells of five different reporting scales](figures/chip_menu.png)

The left panel zooms in on the two switches of a menu with unrestricted widths. Grey gives the range of exact thermal weights for which the design works. Black shows which reports still work after allowing two percentage points of arbitrary error. The right panel instead assumes nearest-tick rounding. Each horizontal line is the set of true weights giving one report. An extra tick can move a boundary through precisely the wrong part of the design space.

| Number of equally spaced ticks including 10% and 80% | Any widths | One width ratio |
|---|---|---|
| 2–10 | Impossible | Impossible |
| 11 or 12 | Three | Three |
| 13 | Impossible | Impossible |
| 14–16 | Three | Three |
| 17 | Three | Impossible |
| 18 or more | Three | Three |

At 13 ticks the cell centred at 62.5% spans 59.5833% to 65.4167%. None of the 891 candidates covers it. At 12 ticks row 91 covers the cell containing 60%. At 14 ticks row 100 does. The grids are **not nested**. Subdividing each existing cell would preserve any prior guarantee. The table exhausts the small grids by testing whole cells. From 18 ticks for unrestricted widths and 20 for a common width, even the largest rounding error falls inside the respective three-design bound below. The other successes have explicit three-row witnesses. Every impossibility allows an unlimited menu.

## What if the response is only approximate?

Allow an arbitrary report in [0.1, 0.8] within $\rho$ of the true thermal weight. We optimise the worst permissible error over every deterministic rule depending on the report, including nonmonotone rules. Width restrictions apply to the entire menu. Each entry below is an optimum, rounded for display.

| Widths | Menu size allowed | Rows in order | Maximum error in percentage points |
|---|---|---|---:|
| Free | Three | 312, 93, 558 | 2.077503 |
| Free | Unlimited | 312, 103, 85, 558 | 2.174214 |
| Common | Three | 312, 91, 558 | 1.938165 |
| Common | Unlimited | 312, 91, 82, 558 | 1.948278 |

For example, to tolerate two percentage points, use 312 up to 57.8%, 93 through 62.7%, and 558 above. A common width is impossible under arbitrary two-point error even with more designs. Yet it works on the five-point form, whose maximum rounding error is **2.5 points**. Knowledge of where errors can arise is worth more than reducing their largest magnitude in this case.

## Why these guarantees are sharp

The score is the weighted sum of the three min–max normalised responses, each lower being preferable. The rule must work on the original responses and for **every** cubic thermal surface compatible with all 84 printed rounding intervals, normalising thermal resistance afresh each time. We hold the two other responses and the 891 candidate geometries fixed. The rule has no access to the surface or the other weights. This is a statement about the surrogate archive, with no new CFD measurements or fabrication tolerances.

1. **The menu lower bound.** In order of resistance, pressure and nonuniformity, consider weights $(.8,.1,.1)$, $(.1,.8,.1)$ and $(.6,.1,.3)$. On the original archive their acceptable sets have 190, 66 and 244 elements. The three sets are pairwise disjoint. Also, knowing pressure alone fails at a pressure weight of 0.1. The two extremes for the remaining split force worst regret of at least 0.12912 for a common answer (rounded). Knowing nonuniformity alone gives a bound of 0.16404 by the same argument.

2. **An interval for each design.** At thermal weight $x$, the two extreme splits put weight $0.1$ on one other response and $0.9-x$ on the remaining one. For a fixed rival the gap is linear in the split, so both endpoints suffice. Write $d_R,d_P,d_T$ for candidate minus rival. One edge requires
   $$(d_R-d_T)x\le 0.05-0.1d_P-0.9d_T.$$
   Exchange $P$ and $T$ for the other edge. Intersect these half-lines for every rival and surface to obtain $[L_i,U_i]$, possibly empty. Since $x$ is positive, the largest compatible $d_R$ is the only thermal contrast needed for a given pair.

3. **Optimal error.** A report must be safe for its entire uncertainty interval, truncated to [0.1, 0.8]. Erode each interior end of the design interval by $\rho$. The resulting intervals must cover the reporting range. After dropping contained intervals, the remaining endpoints strictly increase together. In a chain, adjacent intervals must overlap before erosion by at least $2\rho$. For three choices use the farthest-reaching first interval and the earliest-starting last one, then maximise the smaller overlap over the middle choice. For an unlimited menu, the smallest consecutive overlap of the sorted list is binding. Skipping an interval cannot improve that bottleneck. Greedily extending to the farthest available right endpoint gives the shortest attaining chain. Repeat within each width group for a common width.

4. **Sharp thermal contrasts.** Let $X$ be the cubic basis at the 84 rows, $y$ their printed thermal responses in millionths and $q_i$ the basis at design $i$. The same rows $a,b$ minimise and maximise the predicted response for all compatible surfaces. Put $n=q_i-q_j$ and $d=q_b-q_a$. For a proposed maximum $v$ of $n^\top c/(d^\top c)$, the file includes a feasible coefficient vector $c$ and signed weights $w$ satisfying
   $$n^\top c=v d^\top c,\quad X^\top w=n-vd,\quad w^\top y+\tfrac12\lVert w\rVert_1=0.$$
   For every compatible $c'$ we have $(n-vd)^\top c'=w^\top Xc'\le0$, and $d^\top c'>0$. Thus $v$ is attained and cannot be exceeded. Linear programming locates a candidate basis. Rationals settle the inequalities.

The calculation starts with deliberately enlarged intervals from outward response bounds. It tightens rows on the current best chain until that chain is attainable. This suffices because even the enlarged intervals cannot give a better result. Only 11 rows and 73 thermal contrasts need exact refinement. The JSON retains fractions for all switch points, radii and dual witnesses. The saved tick lists run from the lowest report upward. An empty list denotes impossibility.

Run from the repository root with the [research dependencies](README.md).

~~~bash
python reanalysis/chip_menu.py --percent 60
python reanalysis/chip_menu.py --check
python reanalysis/chip_menu.py
~~~

The first command looks up a five-point report. The second works from the saved witnesses without invoking a solver. The third solves the linear programs and rewrites the result file.
