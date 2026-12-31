# Models and decisions after the competitions

**[Decisions under changing constraints, 46 pages](decisions.pdf)** · [Complete English collection, 142 pages](collection.pdf) · [Earlier overview, 23 pages](studies.pdf) · [Portfolio](../README.md) · [Authorship and use of AI](../RESEARCH.md)

The collection opens with two page ranges per project. Select a page range under **Paper** for the earlier English treatment or **Further work** for the new study. Pages 2–96 keep their earlier positions. The new volume occupies PDF pages 97–142 and has its own linked contents, page numbers and methods. [Volume source](decisions.tex) · [Sample chapter](chapters/power.tex) · [Figures](policy_figures.py) · [Earlier overview source](studies.tex)

## Decisions under changing constraints

These page numbers refer to the standalone volume. Each study links to the model, assumptions and commands. The last column opens a numerical result or a working decision rule.

| Pages | Study and method | Calculation or decision |
|---:|---|---|
| [2](decisions.pdf#page=2) | [A measurement with zero value on its own](../lxb-noise-adaptive-quantum-compiler/alarms.md#a-direct-test-of-diminishing-returns) | [Adverse readings for 38 cases](../lxb-noise-adaptive-quantum-compiler/results/extension/e21_complements.csv) |
| [3–4](decisions.pdf#page=3) | [Robot procurement across budgets](../math-weekly2026-robot-deployment/pledges.md) | [Stable plans](../math-weekly2026-robot-deployment/results/extension/pledges.csv) · [Seven budgets](../math-weekly2026-robot-deployment/results/extension/obstructions.csv) |
| [5–6](decisions.pdf#page=5) | [Unknown changes in a data centre power cap](../ising-challenge2026-datacenter-qubo/transfers.md#9-the-exact-revision-limit-when-the-next-cap-is-unknown) | [Schedules](../ising-challenge2026-datacenter-qubo/results/extension/e17_sweep.csv) · [Incompatible transitions](../ising-challenge2026-datacenter-qubo/results/extension/e16_exclusions.csv) |
| [7–8](decisions.pdf#page=7) | [Ride commitments at successive quotas](../qpool-quantum-ridepooling/commitments.md) | [All trade-offs](../qpool-quantum-ridepooling/results/extension/e10_summary.csv) |
| [9–10](decisions.pdf#page=9) | [Score decisions before a second review](../fintechathon2026-credit-score-stability/corridor.md) | [Directional forecasts](../fintechathon2026-credit-score-stability/results/extension/e12_direction.csv) · [Exposure limits](../fintechathon2026-credit-score-stability/results/extension/e12_pooled.csv) |
| [11–13](decisions.pdf#page=11) | [Timing energy investment](../simulation-challenge2026-a-energy-transition/timing.md) | [Opening choices](../simulation-challenge2026-a-energy-transition/results/extension/e21_choices.csv) · [Annual accounts](../simulation-challenge2026-a-energy-transition/results/extension/e22_profiles.csv) |
| [14–15](decisions.pdf#page=14) | [Power grid control with limited access](../orsc-grid-frequency-response/availability.md) | [Dispatch by minute](../orsc-grid-frequency-response/results/extension/tail_clock.csv) · [Half-hour windows](../orsc-grid-frequency-response/results/extension/tail_duty_test.csv) |
| [16–18](decisions.pdf#page=16) | [Releasing a World Cup result early](early_result.md) | [Minimax bounds](results/minimax_bounds.csv) · [Early choices](results/release.csv) · [Within dates](results/within_day.csv) |
| [19–20](decisions.pdf#page=19) | [Cooling designs from one reported weight](chip_menu.md) | [Menus and tolerances](results/chip_menu.json) |
| [21–22](decisions.pdf#page=21) | [Equal inclusion in a tasting panel](../mathorcup2026-bigdata-a-beer/pairing.md) | [81-rating card](../mathorcup2026-bigdata-a-beer/results/extension/pairing/card_81.csv) · [All budgets](../mathorcup2026-bigdata-a-beer/results/extension/pairing/joint.csv) |
| [23–26](decisions.pdf#page=23) | [Laboratory stock](../mathorcup2026-bigdata-a-beer/second_round/stock.md) and [all whole-style partitions](../mathorcup2026-bigdata-a-beer/second_round/partitions.md) | [Kit losses](../mathorcup2026-bigdata-a-beer/second_round/results/extension/stock/outages.csv) · [Assay lotteries](../mathorcup2026-bigdata-a-beer/second_round/results/extension/stock/games.json) |
| [27–28](decisions.pdf#page=27) | [Choosing a warehouse trial](../shuwei2026-c-restocking/comparisons.md) | [85-row card](../shuwei2026-c-restocking/results/extension/comparisons/card.csv) · [Exact solution](../shuwei2026-c-restocking/results/extension/comparisons/exact.json) |
| [29–31](decisions.pdf#page=29) | [Two readout alarms for a compiler](../lxb-noise-adaptive-quantum-compiler/alarms.md) | [Worst losses](../lxb-noise-adaptive-quantum-compiler/results/extension/e19_alarms.csv) · [Permutation means](../lxb-noise-adaptive-quantum-compiler/results/extension/e20_permutations.csv) |
| [32–37](decisions.pdf#page=32) | [Shared production with unpaired demand errors](capacity.md) | [Offline calculator](results/reserve.html) · [All reserves](results/capacity_shared.csv) · [Five examples](results/capacity_windows.csv) · [29 switches](results/capacity_excess.csv) |
| [38–40](decisions.pdf#page=38) | [Choose recipients before offer quotas arrive](../meituan2026-coupon-uplift/commitment.md) | [All quotas](../meituan2026-coupon-uplift/results/extension/e6_summary.csv) · [Narrower ranges](../meituan2026-coupon-uplift/results/extension/e7_bands.csv) |
| [41–42](decisions.pdf#page=41) | [Preserve a specified decision after false replies](reliable_answers.md) | [268 decisions](results/reliable_answers.csv) · [Question procedure](reliable_answers.py) |
| [43–46](decisions.pdf#page=43) | [Substitute actions under a loss limit](one_truth.md) | [Continuous limits](../lxb-noise-adaptive-quantum-compiler/results/extension/e22_limits.csv) · [Question panels](../lxb-noise-adaptive-quantum-compiler/results/extension/e23_panel.csv) · [Decoder](../lxb-noise-adaptive-quantum-compiler/extension/use_panel.py) |

The contact and tasting studies use repeated splits of existing samples. The energy, grid and compiler results concern specified simulations. The credit release contains aggregate results and a public example. The finite optima apply to their stated actions, observations and objectives.

## Distribution shift in the two-message study

The [follow-up on quota distributions](../meituan2026-coupon-uplift/quota_shift.md) extends pages 38–40 beyond the collected edition. The [calculation](../meituan2026-coupon-uplift/extension/e8_quota_shift.py) finds the minimum change in the mix of two messages that erases the higher estimated gain from waiting at 50% reach. [Bounds](../meituan2026-coupon-uplift/results/extension/e8_bounds.csv) · [Attaining distributions](../meituan2026-coupon-uplift/results/extension/e8_witness.csv)

## Common prices and local decisions

The [afterword](common_prices.pdf) on pages 94–96 connects two discrete allocation problems. It gives a sharp bound on the number of departures from a common price when the rounded lower bound is exact. For a quota of 471 request opportunities, 83 optimal count vectors require one departure and another 578 require two at the stated price. In the credit model a change of price can reduce the number of departures even when the optimal decisions stay fixed.

[TeX](common_prices.tex) · [Calculation](common_prices.py) · [Dispatch counts](results/dispatch_overrides.csv) · [Fixed prices](results/dispatch_pairs.csv) · [Other valid prices](results/dispatch_alternatives.csv) · [All covering pairs](results/dispatch_pairs_any_price.csv) · [Score decisions](results/common_prices.csv)

## Questions in the earlier English papers

Some results hold for every feasible decision in a specified model, while others describe held-out data or simulated operation. The linked notes give the assumptions, calculations and limitations.

| Question | Model or calculation | Output to inspect |
|---|---|---|
| [How much service can a purchase guarantee?](../math-weekly2026-robot-deployment/README.md) | Sector optima, common budgets and lexicographic protection of the lowest guarantees | [Offline calculator](../math-weekly2026-robot-deployment/results/extension/procurement.html) |
| [Which assay is worth requesting next?](../mathorcup2026-bigdata-a-beer/second_round/README.md) | Expected change in top-ten detections and stopping at a price | [Sequential](../mathorcup2026-bigdata-a-beer/second_round/results/extension/acquisition/original_summary.csv) · [Five rounds](../mathorcup2026-bigdata-a-beer/second_round/results/extension/acquisition/plate_totals.csv) |
| [How much action should storage reserve?](../orsc-grid-frequency-response/README.md) | Soft threshold, forecast interval and a braking reserve under cumulative budgets | [Simulated periods](../orsc-grid-frequency-response/results/extension/effort_periods.csv) · [Pending commands and errors](../orsc-grid-frequency-response/results/extension/innovation_summary.csv) |
| [Can weights adapt before the day's results arrive?](tournament.md) | Daily constraints and an adaptive log-loss bound | [Daily decisions](results/guarded_paths.csv) · [Adaptive forecasts](results/adaptive_predictions.csv) · [Season totals](results/adaptive_scores.csv) |
| [How does the price of a shortage change demand forecasts?](small_samples.md#a-price-for-undersupply) | Estimate a trend and a reserve from other series under asymmetric loss | [Weights by pattern](results/trend_weights.csv) · [Losses by cost ratio](results/demand_scores.csv) |
| [How much should two tastings move a forecast?](small_samples.md#two-tastings-for-a-new-beer-style) | Finite-population variance and cross-fitted shrinkage | [Attribute errors](../mathorcup2026-bigdata-a-beer/results/extension/e4_attributes.csv) |
| [How many pilots should precede an inventory decision?](pilots.md#restocking) | Optimise when to stop under a mean budget or a hard limit | [Expected cost](../shuwei2026-c-restocking/results/extension/e9_frontier.csv) · [Hard limit](../shuwei2026-c-restocking/results/extension/e9_hard.csv) |
| [Who should get which message?](pilots.md#two-messages) | Exact two-quota assignment and randomised-trial scores | [All allocation policies](../meituan2026-coupon-uplift/results/extension/e5_summary.csv) |
| [How costly is one fewer score exception?](../fintechathon2026-credit-score-stability/thresholds.md) | Compare hard exception budgets with linear penalties | [Two periods](../fintechathon2026-credit-score-stability/results/extension/e8_frontier.csv) · [Development folds](../fintechathon2026-credit-score-stability/results/extension/e9_development.csv) |
| [Can six printed decimals separate the designs?](microchannel.md) | Rational bounds on thermal responses and preference areas | [Grid counts](results/chip_decision.csv) · [Continuous areas](results/chip_area.csv) |
| [When can a service quota save driving time?](../qpool-quantum-ridepooling/pricing.md) | Compare a common price with quotas by period and for the whole sample | [By period](../qpool-quantum-ridepooling/results/extension/e6_quotas.csv) · [Pooled quotas](../qpool-quantum-ridepooling/results/extension/e7_quotas.csv) |
| [How many assignments must change when the peak limit moves?](../ising-challenge2026-datacenter-qubo/transfers.md) | Optimise two schedules jointly under a one-cent tolerance | [Paired schedules](../ising-challenge2026-datacenter-qubo/results/extension/e14_jobs.csv) · [Lower bound](../ising-challenge2026-datacenter-qubo/results/extension/e14_search.csv) · [Offline peak calculator](../ising-challenge2026-datacenter-qubo/results/extension/peak.html) |
| [Where should exact circuit simulation be spent?](../lxb-noise-adaptive-quantum-compiler/evaluation.md) | Compare shortlists at measured scoring times after channel fusion | [Paired times](../lxb-noise-adaptive-quantum-compiler/results/extension/e16_timings.csv) · [Selection errors](../lxb-noise-adaptive-quantum-compiler/results/extension/e16_summary.csv) · [Ablation](../lxb-noise-adaptive-quantum-compiler/results/extension/e17_ablation.csv) |
| [When should investment priorities change?](../simulation-challenge2026-a-energy-transition/priorities.md) | Vary commissioning delays and the price response to shortages | [Price mixtures](../simulation-challenge2026-a-energy-transition/results/extension/e14_blend_summary.csv) · [Revised allocation](../simulation-challenge2026-a-energy-transition/results/extension/e15_panel.csv) · [Fuel switching](../simulation-challenge2026-a-energy-transition/results/extension/e16_thresholds.csv) |

## Starting evidence from the earlier archive

The eleven comparisons below use outputs committed in [810af25](https://github.com/langyao173/math-modeling-portfolio/commit/810af2593a56c97eb57264f438eb186be37855a7). They describe the earlier experiments. Later extensions above use additional calculations, new policies and, in several projects, new simulation inputs. [Archive code](replay.py) · [Campaign table](results/campaigns.csv)

## Statistical unit and target

**1. Pet forecasts.** What changes if the linear regression has seven annual observations instead of five? Match all 1,088 M4 demographic series on target year, method and horizon. At three years, adding two older observations reduces absolute percentage error for 513 series and increases it for 575. The 90th percentile rises from 24.28% to 25.18%. Empirical coverage of the nominal 95% OLS interval falls from 71.97% to 62.50%. These reference-class results give no estimate of the future pet populations themselves. [Paired window comparison](results/pets.csv) · [Input study](../apmcm2024-c-pet-industry/README.md)

**2. Microchannel response surfaces.** A held-out extreme factor level requires extrapolation along that axis. A held-out interior level permits interpolation. Weight each level by its number of predictions, giving 112 edge and 128 interior predictions per response and model. For pressure drop, nominal 95% interval coverage of the Matérn GPR falls from 75.78% in the interior to 45.54% on the edge. The cubic-trend model improves this to 85.94% and 64.29%. The remaining edge deficit matters even when point errors are small. Each grid point occurs in more than one holdout along different axes. The counts cannot be treated as independent trials. [Prediction-weighted coverage](results/chip.csv) · [Input study](../apmcm2026-b-chip-microchannel/README.md)

**3. World Cup probabilities.** The 2026 tournament accounts for 104 of 232 matches. Weighting matches equally favours the combined model over the four-feature refit by 0.00805 log-loss units per match. Weighting the three tournaments equally favours the refit by approximately 0.0042. The combined model has lower log loss than Elo in all three tournaments, by just 0.00077 in 2022. Removing 2022 reverses the refit's advantage over Elo. The omission calculation changes the evaluation weights only. Models are held fixed. [Six models and eight weightings](results/worldcup.csv) · [Match scores](../apmcm2026-llm-a-worldcup/results/extension/e2_match_level_predictions.csv)

**4. Beer chemistry, first round.** How much of the gain from adding style is shared across sensory attributes? Compare the chemistry fusion and the fusion with style on each of the ten secondary splits. Keep reference split 0 separate. Mean test R² improves on 31 of 50 targets, with ten gains in all ten splits. The fruity ester descriptor improves by 0.05876 on average. The floral ester descriptor declines by 0.03924, losing on all ten splits. These are the extremes of a descriptive scan. The splits overlap and do not support 50 independent claims. [All attributes](results/beer.csv) · [Input study](../mathorcup2026-bigdata-a-beer/README.md)

![Sensitivity to weighting, shortlist size, dispatch eligibility and style features](figures/comparisons.png)

## Fixed budgets and operational constraints

**5. Marketing uplift.** A model that improves a ranking across the entire targeting curve can still lose at a fixed budget. For each split and each of seven uplift methods, compare the signs of the Qini gain and the gain in incremental outcome share captured at the top 30%, each relative to the response rule. The signs conflict in 31/140 Hillstrom comparisons, 8/35 Lenta comparisons and 0/70 X5 comparisons. The seven methods share splits. These fractions describe decisions, with no independence assumption. [Method-level counts](results/campaigns.csv) · [Input study](../meituan2026-coupon-uplift/README.md)

**6. Credit stability.** Within each base model, compare the 17 variants on pooled AUC and worst-cohort CVaR of absolute changes. A variant is dominated if another is weakly better on both and strictly better on at least one. Six variants survive in each family. On the stronger base, clipping all changes at ±2 percentage points gives AUC 0.79736 and tail change 2.91 points, against 0.79620 and 6.35 for the gated ±1 rule. The mean event-linked update also moves from −0.408 to −0.055 points. Event responsiveness was not constrained by the two-objective screen. [All 34 choices](results/credit.csv) · [Input study](../fintechathon2026-credit-score-stability/README.md)

**7. Restocking.** Select among three online adaptation rates by the mean positive coverage shortfall below 90% over four validation environments, breaking ties by mean radius. This selects 0.02. Across four test environments its worst coverage is 89.92% at a mean radius of 129.56 mm. The submitted rule reaches 87.37% at 121.85 mm. The conservative worst-environment rule reaches 93.42% at 161.06 mm. The selection criterion was devised after the original study, so this is a retrospective comparison. [All rules](results/restocking.csv) · [Input study](../shuwei2026-c-restocking/README.md)

**8. Ride pooling.** A count of periods overstates how much dispatch value fits the device. At 8× demand, 256 vehicles and 60-second epochs, 10 of 117 periods fit the original joint spin and precision test. They contain 5.09% of the summed optimal period objectives and 3.48% of candidate assignments. At 300 seconds, none of the 24 periods in that fleet fits. These are eligibility shares for frozen period instances. They cannot predict the achieved value of a hardware policy that changes future vehicle locations. [All 20 settings](results/dispatch.csv) · [Input study](../qpool-quantum-ridepooling/README.md)

## Search and simulator sensitivity

**9. Data-centre scheduling.** How much does the best of eight runs exaggerate the typical result? For each cap and energy, retain the final record per seed and enumerate every subset of one, two, four or eight of the eight seeds. Score the best member against the corresponding exact optimum. Without the peak cap, the exact-objective search has a mean gap of 2.076% for one run, 0.930% for four and 0.390% for all eight. Only 35 of 70 four-seed subsets get within 1%. The exact objective is a classical diagnostic. These finite subsets overlap and cost different numbers of runs. [Subset enumeration](results/scheduling.csv) · [MILP reference](../ising-challenge2026-datacenter-qubo/results/extension/e1_full_exact.json)

**10. Quantum compilation.** Rank candidates by the stored scalar log-reliability proxy, preserving generation order for ties. For each circuit take the best exact score in the first k. One candidate matches the full-pool maximum on 53/57 circuits, two on 54/57, and four on 57/57 within 1e−10. The last calculation uses 228 exact evaluations versus 1,520. Eight circuits lack exact scores and are excluded explicitly. This measures potential savings in exact evaluations for these archived pools. It does not time the submitted selector or guarantee the same recall on larger circuits. [Budget curve](results/compiler.csv) · [All circuits](results/compiler_circuits.csv) · [Input study](../lxb-noise-adaptive-quantum-compiler/README.md)

**Does the shortlist transfer?** With one candidate, alternative orderings at an exact proxy tie can recover between 51 and 54 maxima. With three slots the count is always 56 and with four it is always 57. Now choose the smallest budget that works for every tie break on two suites and apply it to the third. The public and generated circuits together suggest three slots. On QASMBench that budget recovers 9 of 10 maxima. The omitted candidate for `qasmbench_qec_en_n5` costs 0.005019 in success probability. The two other held-out suites recover all their scored maxima with four slots. This retrospective split by suite shows why tuning the budget on all 57 can overstate transfer. [Suite-level results](results/compiler_transfer.csv)

**11. Energy transition.** Pair the policy and baseline for each of seven matching assumptions. The policy has lower remaining 2060 net CO₂ and lower cumulative unmet service in all seven pairs. Yet replacing native throughput with observed 2025 throughput and changing the long-term anchor moves 2060 emissions by −925.84 Mt in the baseline and +58.40 Mt under the policy. Changing only the pipeline gives −39.64 and −2.63 Mt. Transferring the baseline sensitivity to the policy would get the sign wrong. The seven cases are deterministic scenarios from one simulator. [Matched scenarios](results/energy.csv) · [Input study](../simulation-challenge2026-a-energy-transition/README.md)

## Reproduce

Run from the portfolio root. The first group uses only Python, NumPy and pandas. These scripts use the data and intermediate tables committed with this edition. They do not download contest material. The two pricing and energy certificates use the Python standard library.

```sh
python -m pip install numpy pandas
python reanalysis/trend.py
python reanalysis/demand.py
python reanalysis/chip_area.py
python reanalysis/tournament.py
python reanalysis/guarded_forecast.py
python reanalysis/shortlist.py
python reanalysis/allocation.py
python reanalysis/allocation_cost.py
python reanalysis/reinvest.py
python reanalysis/clock_budget.py
python math-weekly2026-robot-deployment/extension/fair_prices.py
python mathorcup2026-bigdata-a-beer/second_round/extension/rankings.py
python mathorcup2026-bigdata-a-beer/second_round/extension/plate_scores.py
python mathorcup2026-bigdata-a-beer/second_round/extension/stop.py
python orsc-grid-frequency-response/extension/review.py
python qpool-quantum-ridepooling/extension/e5_price.py 17 20 32 125
python ising-challenge2026-datacenter-qubo/extension/e7_energy_certificate.py
python fintechathon2026-credit-score-stability/extension/e8_example.py
python qpool-quantum-ridepooling/extension/e6_quotas.py
python qpool-quantum-ridepooling/extension/e7_quota_pricing.py
python qpool-quantum-ridepooling/extension/e7_quota_pricing.py 1080
python reanalysis/common_prices.py
python qpool-quantum-ridepooling/extension/e7_quota_pricing.py --fixed-pair
python shuwei2026-c-restocking/extension/e10_trial.py 24
python shuwei2026-c-restocking/extension/e10_trial.py 24 --hard
python reanalysis/replay.py
python reanalysis/verify.py
```

The credit example uses synthetic records. The argument `1080` prints the selected routes for a pooled quota of 1,080 requests. The afterword calculation uses every reported quota and the three development folds. The `--fixed-pair` run restricts overrides to the first pair in [the ordered table](results/dispatch_pairs.csv). The two inventory commands compare the same numerical budget under different spending constraints. To recompute the stopping policies and the adaptive World Cup bounds, add SciPy.

```sh
python -m pip install scipy
python reanalysis/adaptive_bound.py
python shuwei2026-c-restocking/extension/e8_stopping_budget.py
python shuwei2026-c-restocking/extension/e9_population_budget.py
```

The peak calculation uses the Python standard library. The second command solves several complete schedules and can take several minutes.

~~~sh
python ising-challenge2026-datacenter-qubo/extension/e8_cut_sweep.py
python ising-challenge2026-datacenter-qubo/extension/e9_peak.py
python ising-challenge2026-datacenter-qubo/extension/e11_quote.py 32 --price 0.10
python ising-challenge2026-datacenter-qubo/extension/e11_calculator.py
python ising-challenge2026-datacenter-qubo/extension/e12_reschedule.py
python ising-challenge2026-datacenter-qubo/extension/e13_bottleneck.py
~~~

The two commands at the end optimise over a catalogue of plans. The next calculation establishes the minimum number of revisions at the most demanding threshold over **all** feasible schedules. It reads the supplied price and assignment data. The [derivation and optional price search](../ising-challenge2026-datacenter-qubo/transfers.md#8-a-one-tick-change-that-requires-99-revisions-even-outside-the-catalogue) explain how to construct those inputs.

```sh
python -m pip install numba
python ising-challenge2026-datacenter-qubo/extension/e14_revisions.py
```

For the first group the development environment used Python 3.13.5, NumPy 2.3.2 and pandas 2.3.1. The [microchannel certificates](microchannel.md#reproduce), [pilot comparisons](pilots.md#commands), [beer model](small_samples.md#two-tastings-for-a-new-beer-style), [credit batches](../fintechathon2026-credit-score-stability/thresholds.md#inputs), [circuit timing experiments](../lxb-noise-adaptive-quantum-compiler/evaluation.md#commands-and-scope) and [energy simulations](../simulation-challenge2026-a-energy-transition/priorities.md#commands) have separate regeneration commands. The heavier studies specify their own environments. The original competition papers and all earlier models remain in the corresponding project folders.

The [production reserve study](capacity.md#computation) calculates all pair probability caps, then compares the resulting choices to the ones obtained by counting shortage pairs alone. With the supplied tables, `python reanalysis/reserve_tool.py` builds the calculator using only the standard library.

For the graphics and English papers, install Matplotlib, PyMuPDF and pdfLaTeX with Latin Modern. The figures were drawn with Matplotlib 3.10.5. Build the figures before compiling the papers.

```sh
python -m pip install matplotlib pymupdf
python reanalysis/figures.py
python reanalysis/decision_figures.py
python reanalysis/policy_figures.py
python reanalysis/build_edition.py math-weekly2026-robot-deployment/paper/robot_deployment.pdf
python reanalysis/build_edition.py mathorcup2026-bigdata-a-beer/second_round/paper/beer_warnings.pdf
python reanalysis/build_edition.py orsc-grid-frequency-response/paper/grid_frequency.pdf
python reanalysis/build_studies.py
cd reanalysis
pdflatex -halt-on-error decisions.tex
pdflatex -halt-on-error decisions.tex
python collection.py
pdflatex -halt-on-error studies.tex
pdflatex -halt-on-error studies.tex
```

The three `build_edition.py` commands compile the new projects. `build_studies.py` combines the project-specific TeX files with sections of `studies.tex` for the other eleven papers and also builds the afterword. `policy_figures.py` draws the 21 figures of the new volume from the published results. Compile `decisions.tex` twice to resolve page references. The final assembly in `collection.py` combines the fourteen papers, the common-price afterword and the new volume. It links the original and later studies in the contents and preserves internal navigation. The original submissions remain separate archival documents. The cross-project volume links directly to the methods. Rebuilding can change PDF metadata. New analysis code is [MIT licensed](LICENSE). New text and figures follow CC BY 4.0. Source data retain their original terms.

## Research website and one-page overview

The [reading site](https://langyao173.github.io/math-modeling-portfolio/) uses the Markdown studies in this repository. The [one-page PDF](../docs/overview.pdf) provides a shorter introduction. To rebuild the site from the repository root, use pdfLaTeX, Python with Beautiful Soup 4 and Pandoc 3.9. After any changes to the quota study, compile its [two-page note](../meituan2026-coupon-uplift/quota_shift.md#code-and-data) before rebuilding the site. The command compiles the brief in a temporary directory so TeX logs stay outside the public website.

~~~sh
python reanalysis/website.py
~~~

The [site builder](website.py) renders equations as native MathML, draws the three homepage figures from the published CSV files, publishes the calculators and writes the [short](../docs/portfolio.txt) and [full](../docs/research.txt) text editions. The [peak calculator](../ising-challenge2026-datacenter-qubo/extension/e11_calculator.py) reads the same schedule records for both editions. The website loads a separate gzip file. Running the calculator builder without arguments regenerates the self-contained offline HTML file. The chapter links refer to PDF pages of the [collected edition](collection.pdf). Source files for the brief and typography are [overview.tex](overview.tex) and [site.css](../docs/site.css).
