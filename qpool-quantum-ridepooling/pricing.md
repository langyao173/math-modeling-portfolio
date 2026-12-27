# How much extra driving is one more request worth?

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

The method can leave a gap on other conflict graphs. It does not assert integrality for arbitrary ride pooling. These computations cover the [submitted snapshots](results/stage2/contest_replay) with 8, 16, 32 or 48 vehicles at 60 or 300 seconds, seed 11. They hold future states fixed. The results do not project a changed dispatch policy through time or measure device performance. The separate [density study](results/extension/e3_density_runs.csv) changes demand and the replay itself.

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
