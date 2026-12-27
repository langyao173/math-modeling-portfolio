# Robot procurement when a supplier can fail

**Fifth Math Weekly National Undergraduate Mathematical Modelling Competition · Undergraduate Second Prize**

[English research paper](paper/robot_deployment.pdf) · [Archived submission](paper/robot_deployment_zh.pdf) · [Model](extension/outage.py) · [Service frontier](results/extension/service_frontier.csv)

[Preserving service, pp. 3–4](../reanalysis/decisions.pdf#page=3) · [All fourteen studies](../reanalysis/collection.pdf)

What does it cost to retain at least 30% of each sector’s service target if any two suppliers stop supporting the installed fleet? **CNY 1.5248 million** in normal net present value. Public reception accounts for most of the cost of going from 20% to 30%. Emergency response drives the next increase to 40%. Each sector can also set its own guarantee.

Download the [offline calculator](results/extension/procurement.html) and open it in a browser. Choose the outage count and seven service guarantees. The calculator prices the order, identifies the limiting suppliers, and exports site configurations to CSV. The outage lasts the full service life and all committed costs remain payable.

For a fixed NPV loss limit the calculator maximises the lowest guarantee first, then the second lowest and so on. To preserve negotiated commitments, enter them and select “Lock current targets”. These floors stay fixed across trial budgets until you unlock them. With two outages, retaining the allocation at 150 and lifting the minimum to 30% costs 170.16009945 in units of CNY 10,000. Enter **170.17** to round up to the next available limit. [Derivation and results](paper/robot_deployment.pdf)

## Keeping every promise as funding increases

The [stable procurement rules](pledges.md) let a city announce a path before it knows its final budget. Under any two supplier losses, matching the unrestricted leximin rank at every budget while keeping every sector's guarantee nondecreasing requires a uniform reserve of **CNY 1.805171 million** in forgone normal NPV. Seven particular budgets force this amount. Every six of them are compatible with a smaller reserve. The [offline calculator](results/extension/procurement.html) offers cash and percentage rules alongside the original allocation and locked commitments.

## The price of a service promise

| Common target retained after any two losses | Units | Normal NPV given up, CNY 10,000 | Increase from previous row | Largest contributor to the increase |
|---|---:|---:|---:|---|
| 10% | 37 | 39.04 | — | — |
| 20% | 37 | 40.75 | 1.72 | Elder care, 100% |
| 30% | 38 | 152.48 | 111.72 | Public reception, 67.3% |
| 40% | 42 | 607.05 | 454.57 | Emergency response, 67.0% |

![Price of service protection and sector contributions](figures/extension/pricing.png)

[Price curve](results/extension/price.csv) · [Cost by sector](results/extension/sectors.csv) · [512 subsets of upgraded sectors](results/extension/coalitions.csv) · [Site decisions](results/extension/menu_plans.csv)

**Why a lookup table can solve a citywide integer problem.** With fixed sites, no transfers and separate service requirements, normal value adds across sectors. For every whole percentage from 0 through 100, solve each sector independently. A solution at a lower requirement remains optimal at any higher requirement it already meets. This gives [83 single-outage and 127 pair-outage intervals](results/extension/menu.csv).

For each of the three shared budgets, sum the largest use among the stored optima in each sector. Even that sum consumes [at most 53.031% of the applicable limit](results/extension/budget_bound.csv). Thus any concatenation of these local optimisers is feasible. The sum of their objectives is also an upper bound on the coupled optimum. This proves optimality for every feasible request in the menu, including 19,125,774,271,296 vectors of whole percentages under two losses. Many vectors yield the same purchase. Spending caps, coefficients or transfer rules must be recomputed if the setting changes.

## How much does keeping a promise cost?

The calculator also accepts a cap on forgone normal NPV. First maximise the **lowest** promised whole percentage, then the second lowest, continuing through all seven. This is the leximin criterion. A cap limits the value lost under normal operation. The purchase and operating budgets still apply separately. The checkbox takes the current seven entries as binding minimum promises. It allows the order to be redesigned before purchase.

| Loss cap, CNY 10,000 | Earlier promises | Inspection | Hotels, retail | Elder care | Medical | Reception | Emergency | Education | Loss used |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 150 | None | 46 | 52 | 48 | 43 | 39 | 27 | 38 | 147.82 |
| 153 | None | 46 | 41 | 40 | 43 | 39 | 30 | 36 | 152.87 |
| 153 | Keep row 1 | 55 | 52 | 48 | 43 | 39 | 27 | 38 | 152.30 |

Entries are percentages under any two losses. Reaching at least 30% everywhere while preserving row 1 costs 170.16009945 in the same units. With cap inputs in increments of 0.01, enter **170.17**. The example illustrates why increasing the cap does not protect each sector separately. A reallocation can raise a low guarantee by lowering several higher ones. Across the 657 adjacent changes in the pair-outage frontier this occurs 219 times. These are counts of price changes, with no assumed distribution of budgets.

![Fair service levels as the permissible loss of normal value increases](figures/extension/fairness.png)

**Why the calculation is exact on the published menu.** Every target inside one interval has the same least cost. Take its right endpoint. After processing a subset of sectors, compare two equally long sorted vectors. At the smallest percentage with different counts, the vector with fewer occurrences wins. Appending the same remaining choices adds the same counts, so their order cannot reverse. Discard a partial vector whenever a weakly better vector costs no more. Iterate this operation after each additional sector, keeping the least expensive solution on ties and then the lexicographically smallest vector in sector order. A lower promise restricts the offers in just that sector before combination.

This yields [843 single-loss and 658 pair-loss price thresholds](results/extension/fair_prices.csv). The [Python calculation](extension/fair_prices.py) and the offline calculator use integer differences of the published menu values scaled by `10^12`. The sector values themselves come from numerical integer solves.

## Simultaneous financial and service targets

**One fleet for four guarantees.** An outage can affect revenue in many sectors at once. The [joint model](extension/tradeoffs.py) therefore keeps the supplier scenarios coupled. It maximises the smallest fraction of attainable improvement in four objectives, measured from the nominal plan towards each separate optimum under the same normal-value cap. At **1%** the [37-unit purchase](results/extension/compromise_plans.csv) secures at least **91.3%** of each improvement. Worst lifecycle NPV is CNY 61.84 million after one loss and 38.82 million after two. The corresponding minimum fractions of service targets are 58.82% and 27.63%. See [individual optima and trade-offs](results/extension/compromise.csv).

The standalone [calculator](results/extension/procurement.html) prices service promises. Download the raw file to open it locally. For the same quote from the command line, the first number specifies how many suppliers fail. The next seven are percentages for inspection, hotels and retail, elder care, medical assistance, public reception, emergency response and science education, in that order.

~~~sh
python extension/menu.py --quote 2 30 30 30 30 30 30 30
~~~

## The competition problem

The contest entry links product eligibility, ranking, placement and staged procurement. It checks all 1,728 site–product pairs, retains 186 admissible pairs and finds two sites without an eligible product. Its recommended plan covers 95.5% of tasks. The original analysis of supplier exit allows a new procurement decision. The extension asks what happens if the entire order is already committed.

## What a small sacrifice buys

![Worst lifecycle NPV of each selected fleet after one and two outages](figures/extension/outages.png)

Each design chooses one configuration per site and respects normal spending and service constraints. Surviving units absorb tasks within the same site in descending fit order. No new purchase, insurance, inter-site transfer or cost refund is allowed. The table reports **million CNY**. Machine-readable outputs use **ten thousand CNY**.

| Design | Normal loss cap | Normal NPV | Worst of 12 singles | Worst of 66 pairs |
|---|---:|---:|---:|---:|
| Nominal | 0 | 86.02 | 40.13 | 14.56 |
| Single outage | 0.5% | 85.59 | 62.89 | 39.54 |
| Pair outage | 0.5% | 85.59 | 62.67 | 39.85 |
| Single outage | 1% | 85.20 | 63.87 | 37.62 |
| Pair outage | 1% | 85.21 | 63.07 | 41.13 |
| Single outage | 2% | 84.31 | 64.51 | 38.94 |
| Pair outage | 2% | 84.31 | 63.16 | 42.23 |

The 1% single-outage design protects more single-outage value than the 0.5% design, yet its worst pair outcome is lower. The **set of failures** matters as much as the cap. A financial guarantee also leaves service exposed. The lowest overall task coverage across pairs for the 0.5% single-outage plan is 51.8%. Coverage floors apply before disruption.

## The weakest service sector

For a given outage, divide each sector's task coverage by its own normal target. The service guarantee is the lowest such ratio over all seven sectors and all losses of the specified size. The denominator is 85% in six sectors. For public reception the attainable floor is approximately 80.42%. A guarantee of 60% in a sector with an 85% target thus means 51% of demand.

The two science education sites each have 21 configurations. Every citywide choice contains one of the 441 local pairs. Even if all other sites and spending limits are ignored, the best of the 441 worst-case ratios is an upper bound for the whole city. [Enumeration](results/extension/two_sites.csv) and [feasible purchases](results/extension/service_plans.csv) give matching upper and lower bounds. Without the normal NPV cap, protecting against single outages retains 86.84% of each target with 46 units. Protecting against pairs retains 47.86% with 42 units. In science education that covers **73.81% and 40.68% of demand**, respectively. [Sector checks](results/extension/service_stress.csv) · [Independent verification](../reanalysis/verify.py)

What does this cost at the same normal-value budget? The service-first rule maximises the minimum service ratio and then maximises worst NPV subject to that ratio. Both rules use **the same loss cap, outage set and costs**.

| Suppliers lost | Normal loss cap | Value first, target retained | Service first, target retained | Value first, worst NPV (million CNY) | Service first, worst NPV (million CNY) |
|---|---:|---:|---:|---:|---:|
| 1 | 0.5% | 27.83% | 58.82% | 62.89 | 58.08 |
| 1 | 1% | 27.83% | 60.87% | 63.87 | 60.43 |
| 1 | 2% | 27.83% | 65.02% | 64.51 | 59.71 |
| 2 | 0.5% | 0% | 24.77% | 39.85 | 17.32 |
| 2 | 1% | 0% | 27.83% | 41.13 | 38.76 |
| 2 | 2% | 0% | 30.96% | 42.23 | 32.67 |

![Minimum service and net present value under matched loss caps](figures/extension/joint.png)

A zero means that **at least one sector** can lose all service. The city can still have positive aggregate NPV. The worst service and worst NPV can occur under different outages. At a higher loss cap the service-first rule can secure a stronger service guarantee. Enforcing that higher target can reduce the secondary financial objective. [Decisions and solver gaps](results/extension/joint.csv) · [All 468 checks](results/extension/joint_stress.csv) · [Selected sites](results/extension/joint_plans.csv)

If the planner could see the failed suppliers before purchasing and ignore costs, all targets could be met for each single loss. Even then, losing M08 and M09 leaves at most 76.32% coverage in emergency response. This [perfect-information bound](results/extension/service_limits.csv) addresses a different question from the fixed-order guarantee.

## Reproduce without the workbook

Run from this directory. Python 3.13, NumPy, pandas and SciPy with HiGHS suffice for the extension. The solve can take several minutes.

```sh
python -m pip install numpy pandas scipy
python extension/outage.py
python extension/protect_service.py
python extension/joint.py
python extension/tradeoffs.py
python extension/sectors.py
python extension/menu.py
python extension/fair_prices.py
python extension/calculator.py
```

The scripts solve the value and service problems, compute the prices, sector contributions and menu, then enumerate the leximin frontier. The last embeds the menu and [product counts](extension/products.csv) in the offline calculator. The quote command above can use the stored tables directly.

* [options.csv](extension/options.csv) contains 2,488 configuration choices, their normal service contributions as fractions of the sector targets, normalised budget use and lifecycle payoffs. Site and option indices are zero-based. Four of the twelve suppliers have no exposure.
* [interactions.csv](extension/interactions.csv) gives the extra pair term for configurations with overlapping fallback capacity. Single losses cannot simply be added. All choices are retained before minimax optimisation, including those that would be removed by a normal-operation dominance test.
* [service_terms.csv](extension/service_terms.csv) gives the maximum site demand and the capacity attributable to each supplier, all divided by the service target for the sector. The served fraction is capped at site demand.
* [Single frontier](results/extension/frontier.csv) and [pair frontier](results/extension/pair_frontier.csv) include the solver gaps. The two selection files give every chosen site option. [Single-design stress](results/extension/stress.csv) and [pair-design stress](results/extension/pair_stress.csv) independently rescore all 12 returned plans against 78 outages each using the workbook. Plans include repeated reference cases. Other tied optima may have different cross-scenario performance.

## Rebuild from the competition inputs

Use a separate working copy to keep the archived outputs intact. Place the organisers' corrected workbook in `data/附件.xlsx` (SHA-256 `280bb92b1b2502e3c2487d5bb1c604ff170eaf96d904460f6e2c75269479a554`). The workbook and fonts are external inputs. [common.py](code/common.py) and [the audit](results/s0_audit.json) identify the eight remaining mislabelled numeric columns.

```sh
python -m pip install -r requirements.txt
python code/run_all.py
python extension/make_options.py
python extension/outage.py
python extension/service_limits.py
python extension/protect_service.py
python extension/joint.py
python extension/check_plans.py
```

The 34 competition scripts use seed 20261127 and ten evolutionary seeds 20261127–20261136. The full run includes the evolutionary benchmark, integer efficiency tests, sharing, rolling procurement, plots and tables. For the new study alone, skip `code/run_all.py`. Its results are independent of the evolutionary archive. See [replay notes](REPLAY.md) for differences across environments.

The competition PDF is byte-preserved. The XeLaTeX source in [paper/main.tex](paper/main.tex) uses installed Times New Roman, SimSun and KaiTi and references the single copy of the Python sources in `../code`. The competition plots also use Windows fonts. The [English edition](paper/extended_edition_src/main.tex) concludes with seven pages on supplier outages, labelled E-1 to E-7. Figure and edition rebuild commands are in the [portfolio guide](../reanalysis/README.md).

Code is under [MIT](LICENSE). Author-created text and figures follow the portfolio's CC BY 4.0 terms. These terms do not cover organiser data or third-party materials.
