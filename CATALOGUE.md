# Research catalogue

**langyao173** · [2+2 undergraduate dual degree](RESEARCH.md#education)<br>
Jiangxi University of Finance and Economics · University of Southampton

[Research website](https://langyao173.github.io/math-modeling-portfolio/) · [One-page overview](https://langyao173.github.io/math-modeling-portfolio/overview.pdf) · [English collection, 142 pages](https://langyao173.github.io/math-modeling-portfolio/collection.pdf) · [Complete research notes in plain text](https://langyao173.github.io/math-modeling-portfolio/research.txt)

I independently completed the competition modeling, programming and writing behind these 14 studies from 2024 to 2026. I led the subsequent research. I used generative AI to question assumptions, explore alternative formulations and help with implementation and writing. The [research record](RESEARCH.md) links each competition paper and distinguishes the stages of the work.

## Selected work

- **Operations research.** A power limit can change in either direction. [See why a single starting schedule matters for 588 jobs](https://langyao173.github.io/math-modeling-portfolio/scheduling.html#9-the-exact-revision-limit-when-the-next-cap-is-unknown).
- **Statistics and data science.** The value of waiting for an email quota depends on how many customers the campaign reaches. [Read the two-page case with Python code](https://langyao173.github.io/math-modeling-portfolio/quota-shift.pdf) or [follow the optimal transport calculation](https://langyao173.github.io/math-modeling-portfolio/quota-shift.html).
- **Scientific computing.** A control action takes two minutes to affect grid frequency. [Compare a simulated controller with a bound that holds even under perfect foresight](https://langyao173.github.io/math-modeling-portfolio/grid.html).
- **Applied mathematics.** A prescribed decision needs two questions under truthful replies. [Why do five suffice when one reply can be wrong?](https://langyao173.github.io/math-modeling-portfolio/questions.html)

[Calculation guide](reanalysis/README.md) · [Python implementation of the quota study](https://langyao173.github.io/math-modeling-portfolio/quota-shift.py.txt) · [Aggregate estimates](https://langyao173.github.io/math-modeling-portfolio/bounds.csv)

## Decisions under changing constraints

A choice can be optimal at each budget and impossible to maintain across budgets. The follow-up studies ask what to decide early and what to leave open. In the [46-page volume](reanalysis/decisions.pdf), an introduction on complementary measurements leads to four questions. Which promises can last as resources change? When should a decision be made? What is worth measuring? How much flexibility should be kept until demand is known?

The [chapter guide](reanalysis/README.md#decisions-under-changing-constraints) links each result to its underlying tables. The [full collection](reanalysis/collection.pdf) gives each project two page ranges, one for the earlier English paper and one for its follow-up.

| Study | Decision | Result |
|---|---|---|
| [Robot procurement](math-weekly2026-robot-deployment/pledges.md) | Keep every named sector's service guarantee as the budget rises | Seven budgets force a reserve of CNY 1.805171 million under two supplier outages. Every six of them allow less. [Calculator](math-weekly2026-robot-deployment/results/extension/procurement.html) |
| [Data centre scheduling](ising-challenge2026-datacenter-qubo/transfers.md#9-the-exact-revision-limit-when-the-next-cap-is-unknown) | Publish one schedule before the next power cap is known | Within one US cent of minimum risk, the sharp revision limit for 588 jobs rises from 99 to 100 as the permitted step increases from 4.416 to 4.417 W. |
| [Energy investment](simulation-challenge2026-a-energy-transition/timing.md) | Choose when to change investment priorities | One construction threshold attains the best of 4,478,976 timing policies on the model grid. In a separate 360,448-scenario challenge it avoids an increase in four cumulative quantities at each year-end through 2070. |
| [Ride admission](qpool-quantum-ridepooling/commitments.md) | Raise service quotas without repeatedly withdrawing places | With one withdrawal and one extra minute allowed per step, 19 exact trade-offs run from 93 withdrawals at six extra minutes to 75 at 25. |
| [Score stability](fintechathon2026-credit-score-stability/corridor.md) | Preserve the next review list before seeing it | A band for the future cutoff matches the Strong S hindsight minimum of 40 exceptions across three folds. Learning which side to protect changes 26 first scores instead of 347 on these histories. |
| [Grid response](orsc-grid-frequency-response/availability.md) | Choose which half hour can use the actuator | At gain 14 the historical choice incurs 4,399 violations. A window starting on the hour forces at least 5,473 even with foresight. |
| [Forecast timing](reanalysis/early_result.md) | Settle one match before the other forecasts on its date are due | On fixed expert boards, the best choices are Colombia vs Japan, Cameroon vs Serbia and Canada vs Qatar. A local covariance calculation explains why the other matches matter. |
| [Chip cooling](reanalysis/chip_menu.md) | Ask only the thermal weight | Three geometries with one width ratio suffice on a scale of 12 or 14 ticks. With 13 ticks, no single geometry among 891 works throughout the cell containing 60%. |
| [Sensory panels](mathorcup2026-bigdata-a-beer/pairing.md) | Give every beer an equal chance of being tasted | With a learned partner and 81 ratings, average error on untouched beers is 0.8308. Two beers chosen uniformly with 100 ratings score 0.8316. |
| [Laboratory screening](mathorcup2026-bigdata-a-beer/second_round/partitions.md) | Choose one assay before the styles are grouped | Across all 1,362,350 partitions, eugenol gives the highest mean. Six options are necessary to guarantee five expected detections, seven to maximise that floor. [Kit inventory](mathorcup2026-bigdata-a-beer/second_round/stock.md) |
| [Warehouse pilots](shuwei2026-c-restocking/comparisons.md) | Select comparisons under a hard cap of 24 calls | An optimal card tests five rules and deploys only three. Worst regret drops from 0.012065 to 0.005967. [Next comparison](shuwei2026-c-restocking/extension/e15_next.py) |
| [Pet demand](reanalysis/capacity.md) | Share production after orders arrive | With two units per dog and one per cat, the largest reserve saving is 39.922% just after separate lines first get more expensive. The three scenarios have 2,694 optimal shared reserve intervals. [Offline calculator](reanalysis/results/reserve.html) |
| [Email campaigns](meituan2026-coupon-uplift/commitment.md) | Lock the recipients before the two message quotas are known | A lottery for the last place attains the fitted minimax bound in all 150 cases. Under boosting, the estimated gain from waiting changes from −0.90 to +1.30 visits per thousand as contact rises from 30% to 50%. |
| [Quantum compilation](lxb-noise-adaptive-quantum-compiler/alarms.md) | Spend the second bit on another readout location or a more precise reading | Two preselected locations beat the best precise single reading in 224 of 264 simulated cases. Letting the first bit choose the second location improves worst regret in 101. |

## Different quota distributions

A [later calculation](meituan2026-coupon-uplift/quota_shift.md) extends the mailing study in the collection. With boosted predictions, a protected early list and the same average mix of the two messages, four pairs of quotas suffice to erase the higher estimated value of waiting at 50% reach. The smallest average change in the planned share is 9.22 percentage points. [Joint distributions](meituan2026-coupon-uplift/results/extension/e8_witness.csv) · [Code](meituan2026-coupon-uplift/extension/e8_quota_shift.py)

## Five questions when one answer may be wrong

Every prescribed decision that needs exactly two sequential threshold questions with truthful replies needs **five** if one answer can be wrong. For up to $e$ incorrect replies the exact count is $3e+2$. This applies to the four cooling menus and to 224 of the compiler's 264 readout rules. In 137 rules, committing to all comparisons before seeing a reply raises the one-error cost to nine questions.

[Proof and examples](reanalysis/reliable_answers.md) · [Interactive questions](reanalysis/reliable_answers.py) · [All 268 rules](reanalysis/results/reliable_answers.csv)

### If any route meeting a loss limit is acceptable

With two questions and one possibly false reply, a strict gain over a constant decision requires four distinct actions. Ten of the 264 simulated pools admit such a gain. With three questions and up to two false replies, no pool does. On two calibrated panels the exact cost of a prewritten questionnaire is $5e+3$ for any error allowance $e$.

[Why a single truthful reply can help](reanalysis/one_truth.md) · [Use the policies](lxb-noise-adaptive-quantum-compiler/extension/use_panel.py) · [All 41 improving sets of routes](lxb-noise-adaptive-quantum-compiler/results/extension/e22_quartets.csv)

## When does a common price work?

A price per request can give the exact total driving cost after rounding. Can the dispatcher also use that price to assign every route? Across 435 recorded periods, 47 of 1,408 pooled quotas require an exception. **Two periods designated in advance suffice for every quota**, with at most one used per plan. No single period suffices, even if the price changes with the quota.

The [three-page afterword](reanalysis/common_prices.pdf) derives a sharp bound for integer costs and applies it to ride pooling and credit scores. In the score study, the price giving the strongest cost bound requires overriding all three folds at a budget of 30 exceptions in the Strong S model. A different price implements the same allocation of 38 edits with one override.

[Calculation](reanalysis/common_prices.py) · [Dispatch pairs](reanalysis/results/dispatch_pairs_any_price.csv) · [All 44 credit decisions](reanalysis/results/common_prices.csv)

## Procurement, laboratory screening and frequency control

### [Robot procurement after supplier failure](math-weekly2026-robot-deployment/README.md) · Math Weekly, undergraduate Second Prize

**What would another ten percentage points of guaranteed service cost?** Protecting 20%, 30% or 40% of every sector's target after any two suppliers fail costs CNY 0.408, 1.525 or 6.070 million in normal net present value. Public reception accounts for most of the first increase and emergency response for most of the second. Outages last the full service life with no replacement or transfer.

A separability argument reduces the citywide choice to 210 intervals across seven sectors and two outage counts. Download the standalone calculator to quote different service commitments and export a site-level purchase list. With two failures, allowing CNY 1.53 million in lost value instead of 1.50 million raises the lowest guarantee from 27% to 30% but lowers three others. Preserving all earlier promises while reaching 30% requires about CNY 1.702 million.

[English research paper](math-weekly2026-robot-deployment/paper/robot_deployment.pdf) · [Archived submission](math-weekly2026-robot-deployment/paper/robot_deployment_zh.pdf) · [Offline calculator](math-weekly2026-robot-deployment/results/extension/procurement.html) · [Sector contributions](math-weekly2026-robot-deployment/results/extension/sectors.csv)

### [Low- and no-alcohol beer, sensory warnings and test selection](mathorcup2026-bigdata-a-beer/second_round/README.md) · MathorCup, second round

**Which sample and which assay should the laboratory request next?** The value of an assay depends on whether it can change admission to a ten-place review list. After 23 routine measurements per beer, 25 additional requests per batch of 50 raise detections from 16.00 to 20.67 out of 59 sensory flags across 250 beers on the original partitions. Testing every beer on all 70 fields gives 21.33. On whole-style holdouts the adaptive and frozen queues tie at 16.67. For laboratories that can process five requests together, a joint rule cuts the number of rounds from 25 to five and detects 21.00 and 14.33 flags on the respective partitions. These are panel-defined sensory outcomes.

[English research paper](mathorcup2026-bigdata-a-beer/second_round/paper/beer_warnings.pdf) · [Archived submission](mathorcup2026-bigdata-a-beer/second_round/paper/beer_warnings_zh.pdf) · [Acquisition algorithm](mathorcup2026-bigdata-a-beer/second_round/extension/acquire.py) · [Budget comparison](mathorcup2026-bigdata-a-beer/second_round/results/extension/acquisition/original_summary.csv)

### [Power-grid frequency response under a running allowance](orsc-grid-frequency-response/README.md) · Operations Research Society of China

**How should a controller ration effort when actions take two minutes to register?** Combine an hourly plan and real-time feedback, shrink small proposals and reserve enough effort to brake to zero. With 4.5 units earned per hour and reference gain 14, a fixed penalty reduces time outside the band from 8,192 to 5,375 minutes while consuming 15.9% less effort than droop under the same cap. With a balance-dependent penalty, accounting for the pending command and last prediction error together reduces violations from 4,903 to 4,780 minutes. The counterfactual simulation covers 50,166 hours from six records.

[English research paper](orsc-grid-frequency-response/paper/grid_frequency.pdf) · [Archived submission](orsc-grid-frequency-response/paper/grid_frequency_zh.pdf) · [Controller](orsc-grid-frequency-response/extension/feedback.py) · [Four allowance levels](orsc-grid-frequency-response/results/extension/effort_summary.csv) · [Delayed correction](orsc-grid-frequency-response/results/extension/innovation_summary.csv)

![Absolute inputs, time outside the frequency band and paired reductions at the reference gain](orsc-grid-frequency-response/figures/extension/effort.png)

## Other projects and their English editions

Each English paper explains the original competition model and presents the subsequent research. The [collection](reanalysis/collection.pdf) includes the three papers above and the eleven below. The archive links preserve the earlier editions in their original languages. [Competition records](RESEARCH.md#competition-records) are listed separately.

| Project | Papers | Research question or result |
|---|---|---|
| [APMCM 2024 C · Pet population (Third Prize)](apmcm2024-c-pet-industry/README.md) | [English](apmcm2024-c-pet-industry/paper/study_en.pdf) · [Archive](apmcm2024-c-pet-industry/paper/Capmcm24201771_paper_en_extended.pdf) | [When a shortage costs nine times as much as excess, a reserve reduces held-out loss by 40.1% on 1,088 demographic series. A reserve around ARIMA performs similarly.](reanalysis/small_samples.md#a-price-for-undersupply) |
| [APMCM 2026 B · Microchannels](apmcm2026-b-chip-microchannel/README.md) | [English](apmcm2026-b-chip-microchannel/paper/study_en.pdf) · [Archive](apmcm2026-b-chip-microchannel/paper/Bapmcm26202913_paper_zh_extended.pdf) | [Two widths tie on a grid of 2,556 preferences. Over continuous weights, the width ratio 0.2225 covers more area for every compatible thermal cubic on the fixed shortlist.](reanalysis/microchannel.md) |
| [APMCM LLM 2026 A · World Cup](apmcm2026-llm-a-worldcup/README.md) | [English](apmcm2026-llm-a-worldcup/paper/study_en.pdf) · [Archive](apmcm2026-llm-a-worldcup/paper/contest_program_notes_zh_extended.pdf) | [Across 232 matches, updating the temperature before each match day cuts the largest observed two-model bound per tournament from 4.159 to 1.539 log-loss units.](reanalysis/tournament.md) |
| [MathorCup 2026 A · Beer chemistry, first round](mathorcup2026-bigdata-a-beer/README.md) | [English](mathorcup2026-bigdata-a-beer/paper/study_en.pdf) · [Archive](mathorcup2026-bigdata-a-beer/paper/MCB2600347_paper_zh_extended.pdf) | [With two tastings of an unfamiliar style, learning an adjustment by attribute lowers standardised mean squared error from 0.861 to 0.832.](reanalysis/small_samples.md#two-tastings-for-a-new-beer-style) |
| [Meituan 2026 · Coupon targeting](meituan2026-coupon-uplift/README.md) | [English](meituan2026-coupon-uplift/paper/study_en.pdf) · [Archive](meituan2026-coupon-uplift/paper/who_buys_because_of_the_coupon_proposal_zh_extended.pdf) | [Allocate two message quotas in O(N log N) time. On randomised email data, matching offers to a fixed list can outperform jointly optimising the list and the offers.](reanalysis/pilots.md#two-messages) |
| [FinTechathon 2026 · Credit scores](fintechathon2026-credit-score-stability/README.md) | [English](fintechathon2026-credit-score-stability/paper/study_en.pdf) · [Archive](fintechathon2026-credit-score-stability/paper/043_report_extended_zh.pdf) | [Across two models, linear penalties miss 20 of 44 nondominated choices on the development folds. A direct budget recovers the entire trade-off between edits and exceptions.](fintechathon2026-credit-score-stability/thresholds.md) |
| [ShuWei 2026 C · Restocking](shuwei2026-c-restocking/README.md) | [English](shuwei2026-c-restocking/paper/study_en.pdf) · [Archive](shuwei2026-c-restocking/paper/CSWBMCM2639496_extended.pdf) | [A stopping rule keeps expected spending within 24 calls for all 45,451 possible mixtures of winners in a 300-seed pool. A hard cap changes the rule.](reanalysis/pilots.md#restocking) |
| [QPool · Quantum ride pooling](qpool-quantum-ridepooling/README.md) | [English](qpool-quantum-ridepooling/paper/study_en.pdf) · [Archive](qpool-quantum-ridepooling/paper/QPool_report_zh_extended.pdf) | [A direct service quota saves up to 14 vehicle minutes in the 435 recorded periods. A common price and at most one exception attain all 1,408 pooled quotas.](qpool-quantum-ridepooling/pricing.md) |
| [Ising Challenge 2026 · Data-centre scheduling](ising-challenge2026-datacenter-qubo/README.md) | [English](ising-challenge2026-datacenter-qubo/paper/study_en.pdf) · [Archive](ising-challenge2026-datacenter-qubo/paper/TAILOR_DC_SAFE_paper_zh_extended.pdf) | [At a capacity threshold of 35.381856 kW, exactly 99 of 588 jobs must change to keep both schedules within one US cent of their respective optima.](ising-challenge2026-datacenter-qubo/transfers.md) · [Peak calculator](https://langyao173.github.io/math-modeling-portfolio/peak.html) · [Offline HTML](ising-challenge2026-datacenter-qubo/results/extension/peak.html) |
| [SpinQ 2026 · Noise-adaptive compilation](lxb-noise-adaptive-quantum-compiler/README.md) | [English](lxb-noise-adaptive-quantum-compiler/report/study_en.pdf) · [Archive](lxb-noise-adaptive-quantum-compiler/report/report_extended.pdf) | [On 24 new simulated error maps, fused channels score eight candidates per input in 0.295 seconds per library at the median. The original two take 0.500 seconds and miss 23 of 264 maxima.](lxb-noise-adaptive-quantum-compiler/evaluation.md) |
| [Simulation Challenge 2026 A · Energy transition](simulation-challenge2026-a-energy-transition/README.md) | [English](simulation-challenge2026-a-energy-transition/paper/study_en.pdf) · [Archive](simulation-challenge2026-a-energy-transition/paper/ACSF2605371_paper_zh_extended.pdf) | [Across 15,606 simulated cases, mixing two price rules reveals a shortage missed at the endpoints. The 2053 switch between coal and gas explains why emissions savings change abruptly.](simulation-challenge2026-a-energy-transition/priorities.md) |

## Run an experiment

Try two decisions from the repository root with the Python standard library.

~~~sh
python shuwei2026-c-restocking/extension/e15_next.py 30
python lxb-noise-adaptive-quantum-compiler/extension/use_panel.py 1352 qasmbench_hs4_n4 --questions 2
~~~

The warehouse result `30` means rule 3 beat rule 0 in the first trial. The next comparison uses rules 0, 1, 3 and 4. In the compiler example enter `0` then `1` to select route 11. The two questions may include one false reply.

The following commands compute the common-price afterword, estimate trends on held-out series and construct daily World Cup forecasts. The [earlier overview](reanalysis/studies.pdf) covers those results.

```sh
python reanalysis/common_prices.py
python -m pip install numpy pandas
python reanalysis/trend.py
python reanalysis/demand.py
python reanalysis/tournament.py
python reanalysis/guarded_forecast.py
```

The [calculation guide](reanalysis/README.md#reproduce) lists additional commands, environments and data requirements. Some studies include all inputs. Others provide derived tables or public examples, with instructions for accessing external data. The original competition papers remain available separately.

Unless a project states otherwise, code is MIT licensed and author-created text and figures are CC BY 4.0. Third-party materials retain their respective terms.
