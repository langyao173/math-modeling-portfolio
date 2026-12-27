# Can a better funded city keep every earlier promise?

Suppose the city has to publish one schedule of service guarantees before it knows the final budget. Funding can rise during negotiations. A published percentage for any of the seven sectors can only rise. The city can still redesign the order before purchase.

At each loss limit the benchmark maximises the seven whole percentages in ascending order, comparing the lowest first. This is leximin. We ask for the smallest extra allowance that lets the city **match or exceed every benchmark in this order**, while keeping each named sector's promise nondecreasing. The allowance measures forgone normal net present value. All shared procurement limits still apply.

[Offline calculator](results/extension/procurement.html) · [All benchmark allocations](results/extension/fair_prices.csv) · [Stable allocations](results/extension/pledges.csv) · [Upgrade paths](results/extension/upgrades.csv)

## Results

| Suppliers lost | Benchmarks | Least fixed allowance, CNY million | Least proportional allowance above each positive limit | Fixed allowance for taking every past sector maximum, CNY million |
|---|---:|---:|---:|---:|
| One | 843 | 1.470333 | 90.318% | 2.500810 |
| Two | 658 | 1.805171 | 55.913% | 3.265998 |

Each optimum is uniform over **all** budgets, including values between benchmark records. The benchmark stays constant between records, so its first price is the hardest to match. The two columns optimise different objectives. With one outage, the path minimising the largest cash increase can require a 111.0% increase at a small budget. The proportional solution brings this down to 90.3% but its largest cash increase rises to CNY 1.578 million. Under two outages one path attains both optima.

The final column takes the running componentwise maximum of the *particular* unrestricted allocations stored in the benchmark file, with the original tie breaking. The city can do better by planning which sector to promote earlier. This comparison concerns promises. Installed units, site assignments and supplier identities can change between two proposed orders.

**Example with two outages.** The calculator uses units of CNY 10,000 and accepts limits in steps of 0.01. At 153 the unconstrained and cash-stable paths differ.

| Rule and limit | Inspection | Hotels and retail | Care | Medical | Reception | Emergency | Education |
|---|---:|---:|---:|---:|---:|---:|---:|
| Unrestricted at 153 | 46 | 41 | 40 | 43 | 39 | 30 | 36 |
| Cash-stable at 153 | 46 | 41 | 48 | 43 | 27 | 30 | 36 |
| Cash-stable at 154.59 | 46 | 41 | 48 | 43 | 33 | 30 | 36 |
| Cash-stable at 154.60 | 46 | 41 | 48 | 43 | 39 | 30 | 36 |

At 154.59 the minimum already reaches 30%. At 154.60 the entire sorted vector first matches or beats the unrestricted vector at 153 on this path. Locking a previously negotiated vector is a different problem, available separately in the calculator.

![Premium across caps and a seven-budget obstruction](../reanalysis/figures/stable_service.png)

## A bottleneck path through the procurement menu

Write $c(x)$ for the sum of the seven sector costs and $r(x)$ for the sorted guarantee vector. The [sector decomposition](README.md) makes this exact for the published one-percentage-point menu. Round each request up to the end of its equal-price interval. This preserves the order of promises at all dates and weakly improves each rank. Combine equal-cost increments. The remaining product has 16,193,520 states with one outage and 82,978,560 with two.

Let $(b_i,r_i)$ be the records of the unrestricted frontier in increasing order. For any non-terminal vector $x$ define

$$
i(x)=\min\{i:r_i>_{\rm lex}r(x)\}.
$$

A move from $x$ to its next level in one sector gives $y$. Charge the edge $c(y)-b_{i(x)}$ for the cash problem, or $c(y)/b_{i(x)}$ for the multiplicative factor. The initial vector is free and its rank meets the zero-budget benchmark. The denominator of every edge is therefore positive.

* Any stable sequence can be refined into a chain of these elementary moves. Every intermediate step costs at most the destination. Until it is taken, the first benchmark that exceeds the current rank is at least the benchmark the sequence is trying to serve. The refinement preserves the allowance.
* Conversely, for each benchmark stop at the first point along the chain with adequate rank. The entering edge bounds the cost of that point against the earliest newly covered benchmark. All other benchmarks crossed on that edge have at least as much funding.

It follows that the least uniform allowance solves

$$
V(x)=\min_{y\text{ next to }x}\max\{w(x,y),V(y)\},\qquad V(x_{\max})=0.
$$

[The dynamic program](extension/pledges.py) represents each cost as integer multiples of $10^{-12}$ menu units. The proportional search proposes a path using floating point. Its largest ratio is then formed exactly from integers. A second pass tests the exact ceiling and its strict predecessor at every record, and minimises total cost over the benchmark records subject to the optimal ceiling. Each record gets equal weight only in this secondary objective. A displayed currency number is rounded.

## Why seven budget limits already force the full cash reserve

For two outages consider benchmark records 564, 565, 568, 570, 573, 575 and 581, numbered from zero. Try to give the city **strictly less** than 180.5171371214 extra menu units at each. The table uses rounded limits. The argument uses their exact values.

| Benchmark | Unrestricted loss | Minimal allocations in isolation | Minimal surviving histories |
|---:|---:|---:|---:|
| 564 | 2,690.6945 | 1 | 1 |
| 565 | 2,758.3429 | 3 | 2 |
| 568 | 2,774.8185 | 6 | 5 |
| 570 | 2,835.4031 | 3 | 1 |
| 573 | 2,851.8787 | 5 | 4 |
| 575 | 2,916.2839 | 7 | 6 |
| 581 | 2,938.8600 | 1 | 0 |

Here a surviving history is represented by its current promises. One can check the counts using only these seven ranks and the sector prices.

For target $t$ in ascending order, a sufficient rank either meets $t$ componentwise or first exceeds it at position $j$. In the latter case the first $j-1$ levels equal their targets and every remaining level is at least $t_j+1$. Enumerate these lower vectors, permute the entries among sectors and round each up to its first adequate menu level. These candidates cover every adequate vector from below. Retain affordable componentwise minima. Combine each surviving earlier allocation with each new candidate by taking the componentwise maximum and apply the same filter. A discarded larger vector can never have a cheaper continuation.

The final set is empty. Removing **any one** of the seven records restores feasibility under the strict bound. Thus all pairs, triples and even six-record subsets of this example miss the obstruction. This is an inclusion-minimal example. The calculation does not assert that every obstruction needs seven records. At the exact optimum, the cash path raises inspection to 90% at record 565 and can keep the same vector through 581.

[Short proof for all four bounds](extension/obstruction.py) · [Exact limits and surviving vectors](results/extension/obstructions.csv)

## Run

From this project, the short proof uses the Python standard library and the checked-in menus and allocations. It checks the upper bounds at all records and the lower bounds on small subsets. The full search uses Python 3.13.5, NumPy 2.3.2 and Numba 0.65.0. The calculator builder also uses pandas and the original project dependencies.

~~~sh
python extension/obstruction.py
python extension/pledges.py
python extension/obstruction.py
python extension/calculator.py
~~~

In the calculator, choose a stable rule and enter the **actual** limit. It returns the last affordable point along the path and displays the extra amount that would match the unrestricted rank. The stable guarantee applies as the limit increases with the same outage count and rule.
