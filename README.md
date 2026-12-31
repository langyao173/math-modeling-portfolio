# langyao173 · Mathematical modeling

**langyao173** · [2+2 undergraduate dual degree](RESEARCH.md#education)<br>
Jiangxi University of Finance and Economics · University of Southampton

[langyao173@outlook.com](mailto:langyao173@outlook.com) · [hy1e25@soton.ac.uk](mailto:hy1e25@soton.ac.uk)

How much flexibility should a decision maker keep until better information arrives? I study that question using discrete optimization, statistical estimation and numerical simulation.

[Research website](https://langyao173.github.io/math-modeling-portfolio/) · [One-page overview](https://langyao173.github.io/math-modeling-portfolio/overview.pdf) · [Research catalogue](CATALOGUE.md) · [English collection, 142 pages](https://langyao173.github.io/math-modeling-portfolio/collection.pdf) · [Plain text](https://langyao173.github.io/math-modeling-portfolio/portfolio.txt)

**My contribution.** I independently completed the modeling, programming and writing for the competition work behind these 14 studies (2024–2026). I led the subsequent research, using generative AI to challenge assumptions, explore new approaches and help implement and communicate the analyses. [About, competition records and AI use](RESEARCH.md)

## Selected research

### How many jobs must a data center reschedule?

A data center assigns 588 jobs before it knows whether its power cap will rise or fall. I built schedules that stay within one US cent of minimum risk cost. If the cap moves by up to 4.416 watts in either direction, at most **99 jobs** need new assignments. Allow one more milliwatt and that limit rises to **100**. I used dynamic programming to prove both limits are tight.

![Schedule A needs 99 edits to reach B and 100 to reach C. A2 needs 102 and 99, respectively.](docs/figures/schedule-edits.svg)

[Construction and proof](ising-challenge2026-datacenter-qubo/transfers.md#9-the-exact-revision-limit-when-the-next-cap-is-unknown) · [Python](ising-challenge2026-datacenter-qubo/extension/e16_fork.py) · [Four schedules](ising-challenge2026-datacenter-qubo/results/extension/e16_pairs.csv)

### When should a retailer finalize a mailing list?

I compared two policies on the Hillstrom randomized email trial with 64,000 customers. One commits to a list that limits worst-case predicted loss. The other waits until the message mix is known. With boosting, waiting cost an estimated **0.90 visits per 1,000** at 30% reach and gained **1.30** at 50%, averaging over all integer quotas. When both campaigns average a 50–50 mix, the smallest average shift in message share that erases this increase is **9.22 percentage points** on the pooled estimates.

![Predicted and held-out gains per 1,000 are +1.14 and −0.90 at 30% reach, then +1.36 and +1.30 at 50%.](docs/figures/mailing-gain.svg)

[Experiment](meituan2026-coupon-uplift/commitment.md) · [Distribution shift](meituan2026-coupon-uplift/quota_shift.md) · [Two-page note](https://langyao173.github.io/math-modeling-portfolio/quota-shift.pdf) · [Python](meituan2026-coupon-uplift/extension/e8_quota_shift.py) · [Results](meituan2026-coupon-uplift/results/extension/e8_bounds.csv)

### Which half hour should a grid controller use?

A storage command takes two minutes to affect frequency. I derived a bound on how much a delayed controller can correct. Across 50,166 simulated hours at the reference gain of 14, starting on the hour forces at least **5,473 minutes** outside the target band, even with perfect foresight. Choosing the start from earlier records gave **4,399 minutes** under the same allowance and used more of it.

![For gains 7, 14 and 28, the selected window yields 6,405, 4,399 and 3,497 minutes outside the band, all below the respective on-hour bounds.](docs/figures/grid-timing.svg)

[Model and bound](orsc-grid-frequency-response/availability.md) · [Python](orsc-grid-frequency-response/extension/duty.py) · [Simulations](orsc-grid-frequency-response/results/extension/tail_duty_test.csv)

## All 14 studies

Each study links to its research notes. The two MathorCup rounds have separate papers and share one of the 13 project folders.

| Study | Selected finding |
|---|---|
| [Data center scheduling](ising-challenge2026-datacenter-qubo/transfers.md) | Two nearly optimal schedules differ by just three jobs, yet each prepares for a different change in the power limit. |
| [Email targeting](meituan2026-coupon-uplift/commitment.md) | A lottery for one place minimizes worst predicted loss across all 3,841 quotas in the 30% contact folds. |
| [Grid frequency](orsc-grid-frequency-response/availability.md) | With a two-minute delay, the controller spends 36.5% of its effort in the last four minutes of each hour at the reference gain. |
| [Robot procurement](math-weekly2026-robot-deployment/pledges.md) | Keeping all seven sectors’ service promises as funding rises requires an extra CNY 1.805 million under two supplier outages. |
| [Ride pooling](qpool-quantum-ridepooling/commitments.md) | Keeping every accepted ride can cost 11 extra driving minutes. One withdrawal per step reduces the required allowance to one minute. |
| [Credit scoring](fintechathon2026-credit-score-stability/corridor.md) | Protecting a range of future cutoffs reduced stability exceptions from 49 to 40 on three development folds. |
| [Warehouse pilots](shuwei2026-c-restocking/comparisons.md) | With 24 simulation calls, an optimal experiment tests five rules and deploys only three. |
| [Pet demand](reanalysis/capacity.md) | When dogs require two units and cats one, shared production saved up to 39.922% of the reserve in the model. |
| [World Cup forecasting](reanalysis/early_result.md) | On the fixed 2022 forecast schedule, Cameroon–Serbia was the most informative result to release early under worst-case log loss. |
| [Sensory prediction](mathorcup2026-bigdata-a-beer/pairing.md) | Across 22 held-out styles, a learned pairing with 81 ratings matched the error of uniform pairing with 100 to within 0.001. |
| [Laboratory screening](mathorcup2026-bigdata-a-beer/second_round/partitions.md) | Across 1,362,350 ways to group beers by style, a single assay selected on the archive averaged 13.97 detections per 50 reviews. |
| [Microchannel cooling](reanalysis/chip_menu.md) | Three designs suffice to stay within 0.05 of the best score among 891 options using one reported preference. |
| [Energy investment](simulation-challenge2026-a-energy-transition/timing.md) | A rule tied to construction delays matched the best of 4,478,976 timing policies in the simulator. |
| [Quantum compilation](lxb-noise-adaptive-quantum-compiler/alarms.md) | Two threshold readings reduced worst-case loss more than one exact reading in 224 of 264 simulated cases. |

## Mathematical results across projects

For a prescribed decision on a fixed input that requires exactly two adaptive threshold questions with truthful answers, I show that **five questions suffice and are necessary** if one answer can be wrong. With up to *e* errors, the minimum is 3*e* + 2. The [proof](reanalysis/reliable_answers.md) applies to cooling designs and circuit selection. [Allowing several acceptable decisions](reanalysis/one_truth.md) changes the bound.

[All research notes in plain text](https://langyao173.github.io/math-modeling-portfolio/research.txt) · [Methods and data](reanalysis/README.md) · [Decisions under changing constraints, 46 pages](reanalysis/decisions.pdf)

Unless a project states otherwise, code is MIT licensed and author-created text and figures are CC BY 4.0. Third-party materials retain their respective terms.
