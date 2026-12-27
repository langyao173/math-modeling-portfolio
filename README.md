# Mathematical modelling portfolio

[Research volume, 23 pages](reanalysis/studies.pdf) · [Methods and calculations](reanalysis/README.md)

Competition projects by **langyao173** and collaborators, University of Southampton / Jiangxi University of Finance and Economics. There are **14 studies in 13 project folders**. The two MathorCup rounds share a directory. Each folder distinguishes the competition submission from later work.

## Three new studies · December 2026

### [Robot procurement after supplier failure](math-weekly2026-robot-deployment) · Math Weekly, undergraduate Second Prize

**What would another ten percentage points of guaranteed service cost?** Protecting 20%, 30% or 40% of every sector's target after any two suppliers fail costs CNY 0.408, 1.525 or 6.070 million in normal net present value. Public reception accounts for most of the first increase and emergency response for most of the second. Outages last the full service life with no replacement or transfer.

A separability argument reduces the citywide choice to 210 intervals across seven sectors and two outage counts. Download the standalone calculator to quote different service commitments and export a site-level purchase list. With two failures, allowing CNY 1.53 million in lost value instead of 1.50 million raises the lowest guarantee from 27% to 30% but lowers three others. Preserving all earlier promises while reaching 30% requires about CNY 1.702 million.

[English research paper](math-weekly2026-robot-deployment/paper/robot_deployment.pdf) · [Archived submission](math-weekly2026-robot-deployment/paper/robot_deployment_zh.pdf) · [Offline calculator](math-weekly2026-robot-deployment/results/extension/procurement.html) · [Sector contributions](math-weekly2026-robot-deployment/results/extension/sectors.csv)

### [Low- and no-alcohol beer, sensory warnings and test selection](mathorcup2026-bigdata-a-beer/second_round) · MathorCup, second round

**Which sample and which assay should the laboratory request next?** The value of an assay depends on whether it can change admission to a ten-place review list. After 23 routine measurements per beer, 25 additional requests per batch of 50 raise detections from 16.00 to 20.67 out of 59 sensory flags across 250 beers on the original partitions. Testing every beer on all 70 fields gives 21.33. On whole-style holdouts the adaptive and frozen queues tie at 16.67. For laboratories that can process five requests together, a joint rule cuts the number of rounds from 25 to five and detects 21.00 and 14.33 flags on the respective partitions. These are panel-defined sensory outcomes.

[English research paper](mathorcup2026-bigdata-a-beer/second_round/paper/beer_warnings.pdf) · [Archived submission](mathorcup2026-bigdata-a-beer/second_round/paper/beer_warnings_zh.pdf) · [Acquisition algorithm](mathorcup2026-bigdata-a-beer/second_round/extension/acquire.py) · [Budget comparison](mathorcup2026-bigdata-a-beer/second_round/results/extension/acquisition/original_summary.csv)

### [Power-grid frequency response under a running allowance](orsc-grid-frequency-response) · Operations Research Society of China

**How should a controller ration effort when actions take two minutes to register?** Combine an hourly plan and real-time feedback, shrink small proposals and reserve enough effort to brake to zero. With 4.5 units earned per hour and reference gain 14, a fixed penalty reduces time outside the band from 8,192 to 5,375 minutes while consuming 15.9% less effort than droop under the same cap. With a balance-dependent penalty, accounting for the pending command and last prediction error together reduces violations from 4,903 to 4,780 minutes. The counterfactual simulation covers 50,166 hours from six records.

[English research paper](orsc-grid-frequency-response/paper/grid_frequency.pdf) · [Archived submission](orsc-grid-frequency-response/paper/grid_frequency_zh.pdf) · [Controller](orsc-grid-frequency-response/extension/feedback.py) · [Four allowance levels](orsc-grid-frequency-response/results/extension/effort_summary.csv) · [Delayed correction](orsc-grid-frequency-response/results/extension/innovation_summary.csv)

![Absolute inputs, time outside the frequency band and paired reductions at the reference gain](orsc-grid-frequency-response/figures/extension/effort.png)

## New results from eleven earlier studies

The English volume covers all eleven studies below. Project titles lead to the source collections. The paper column links to the earlier editions in their original languages. The research column leads to the new English methods and findings.

| Project | Paper | Research question or result |
|---|---|---|
| [APMCM 2024 C · Pet population (Third Prize)](apmcm2024-c-pet-industry) | [PDF](apmcm2024-c-pet-industry/paper/Capmcm24201771_paper_en_extended.pdf) | [Learn how much of a short trend to retain. On 1,088 demographic series the fitted weight drops to 0.115 when the direction changes or either slope is flat.](reanalysis/small_samples.md#when-a-trend-turns) |
| [APMCM 2026 B · Microchannels](apmcm2026-b-chip-microchannel) | [PDF](apmcm2026-b-chip-microchannel/paper/Bapmcm26202913_paper_zh_extended.pdf) | [All compatible cubic thermal surfaces leave two designs tied at 2,406 of 2,556 preferences on the fixed shortlist.](reanalysis/microchannel.md) |
| [APMCM LLM 2026 A · World Cup](apmcm2026-llm-a-worldcup) | [PDF](apmcm2026-llm-a-worldcup/paper/contest_program_notes_zh_extended.pdf) | [Compute the largest fast update that preserves a cumulative log-loss bound before any match on the date is played.](reanalysis/tournament.md) |
| [MathorCup 2026 A · Beer chemistry, first round](mathorcup2026-bigdata-a-beer) | [PDF](mathorcup2026-bigdata-a-beer/paper/MCB2600347_paper_zh_extended.pdf) | [With two tastings of a held-out style, learning an adjustment by attribute lowers standardised MSE from 0.861 to 0.832.](reanalysis/small_samples.md#two-tastings-for-a-new-beer-style) |
| [Meituan 2026 · Coupon targeting](meituan2026-coupon-uplift) | [PDF](meituan2026-coupon-uplift/paper/who_buys_because_of_the_coupon_proposal_zh_extended.pdf) | [Allocate two message quotas in O(N log N) time. Compare changing the list with changing only the message on a randomised trial.](reanalysis/pilots.md#two-messages) |
| [FinTechathon 2026 · Credit scores](fintechathon2026-credit-score-stability) | [PDF](fintechathon2026-credit-score-stability/paper/043_report_extended_zh.pdf) | [For fixed top-decile membership, price the trade between breaking a stability promise and changing another score across two periods.](fintechathon2026-credit-score-stability/thresholds.md) |
| [ShuWei 2026 C · Restocking](shuwei2026-c-restocking) | [PDF](shuwei2026-c-restocking/paper/CSWBMCM2639496_extended.pdf) | [Stop pilot simulations if the first two winners agree. Across ten conditions the three-rule trial saves 15.5% of calls.](reanalysis/pilots.md#restocking) |
| [QPool · Quantum ride pooling](qpool-quantum-ridepooling) | [PDF](qpool-quantum-ridepooling/paper/QPool_report_zh_extended.pdf) | [Compute the entire dispatch curve. At 32 vehicle minutes per request every one of 435 snapshots reaches its maximum count.](qpool-quantum-ridepooling/pricing.md) |
| [Ising Challenge 2026 · Data-centre scheduling](ising-challenge2026-datacenter-qubo) | [PDF](ising-challenge2026-datacenter-qubo/paper/TAILOR_DC_SAFE_paper_zh_extended.pdf) | [A sweep over hourly transfers resolves the peak tie-break for 588 jobs. A menu of 457 schedules covers every feasible peak limit and nondecreasing demand charge to within one US cent.](ising-challenge2026-datacenter-qubo/transfers.md) · [Offline peak calculator](ising-challenge2026-datacenter-qubo/results/extension/peak.html) |
| [SpinQ 2026 · Noise-adaptive compilation](lxb-noise-adaptive-quantum-compiler) | [PDF](lxb-noise-adaptive-quantum-compiler/report/report_extended.pdf) | [Local channel contraction scores all 65 inputs. Sharing the saved arithmetic cuts misses from 23 to 2 in 264 pools. A separate experiment allocates measured time using proxy gaps.](lxb-noise-adaptive-quantum-compiler/evaluation.md) |
| [Simulation Challenge 2026 A · Energy transition](simulation-challenge2026-a-energy-transition) | [PDF](simulation-challenge2026-a-energy-transition/paper/ACSF2605371_paper_zh_extended.pdf) | [Under two scarcity pricing rules and construction delays of up to 50%, a gas priority of 1.0625 raises the minimum simulated CO₂ saving from 149.80 to 212.60 Mt on the search grid.](simulation-challenge2026-a-energy-transition/priorities.md) |

## Run an experiment

From the portfolio root, the following commands fit drift weights on held-out series and construct daily World Cup forecasts from the archived model probabilities.

```sh
python -m pip install numpy pandas
python reanalysis/trend.py
python reanalysis/tournament.py
python reanalysis/guarded_forecast.py
```

The [calculation guide](reanalysis/README.md#reproduce) lists additional commands, environments and data requirements. Some studies include all inputs. Others provide derived tables or public examples, with instructions for accessing external data. The original competition papers remain available separately.

Unless a project states otherwise, code is MIT licensed and author-created text and figures are CC BY 4.0. Third-party materials retain their respective terms.
