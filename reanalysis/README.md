# Models and decisions after the competitions

[Research volume, 23 pages](studies.pdf) · [Portfolio](../README.md) · [TeX source](studies.tex)

## Choose a question

The new work starts from the choice a modeller has to make. Some results hold for every feasible decision in a specified model, while others describe held-out data or simulated operation. The linked notes give the assumptions, calculations and limitations.

| Question | Model or calculation | Output to inspect |
|---|---|---|
| [How much service can a purchase guarantee?](../math-weekly2026-robot-deployment) | Sector optima, common budgets and lexicographic protection of the lowest guarantees | [Offline calculator](../math-weekly2026-robot-deployment/results/extension/procurement.html) |
| [Which assay is worth requesting next?](../mathorcup2026-bigdata-a-beer/second_round) | Expected change in top-ten detections and stopping at a price | [Sequential](../mathorcup2026-bigdata-a-beer/second_round/results/extension/acquisition/original_summary.csv) · [Five rounds](../mathorcup2026-bigdata-a-beer/second_round/results/extension/acquisition/plate_totals.csv) |
| [How much action should storage reserve?](../orsc-grid-frequency-response) | Soft threshold, forecast interval and a braking reserve under cumulative budgets | [Simulated periods](../orsc-grid-frequency-response/results/extension/effort_periods.csv) · [Pending commands and errors](../orsc-grid-frequency-response/results/extension/innovation_summary.csv) |
| [Can weights adapt before the day's results arrive?](tournament.md) | An outcome-wise constraint on each daily forecast | [Daily decisions](results/guarded_paths.csv) |
| [How much trend survives a reversal?](small_samples.md#when-a-trend-turns) | Weighted median for absolute percentage loss | [Weights by pattern](results/trend_weights.csv) |
| [How much should two tastings move a forecast?](small_samples.md#two-tastings-for-a-new-beer-style) | Finite-population variance and cross-fitted shrinkage | [Attribute errors](../mathorcup2026-bigdata-a-beer/results/extension/e4_attributes.csv) |
| [How many pilots should precede an inventory decision?](pilots.md#restocking) | Early stopping averaged over every pilot order | [Trials and cost](../shuwei2026-c-restocking/results/extension/e7_summary.csv) |
| [Who should get which message?](pilots.md#two-messages) | Exact two-quota assignment and randomised-trial scores | [All allocation policies](../meituan2026-coupon-uplift/results/extension/e5_summary.csv) |
| [How costly is one fewer score exception?](../fintechathon2026-credit-score-stability/thresholds.md) | Order statistics and a two-period threshold sweep | [Weighted optima](../fintechathon2026-credit-score-stability/results/extension/e7_two_periods.csv) |
| [Can six printed decimals separate the designs?](microchannel.md) | Rational bounds over a set of thermal surfaces | [Candidate counts](results/chip_decision.csv) |
| [What time value saturates dispatch?](../qpool-quantum-ridepooling/pricing.md) | Integer packing certificates over all prices | [Price intervals](../qpool-quantum-ridepooling/results/extension/e5_frontier.csv) |
| [What peak preserves minimum risk cost?](../ising-challenge2026-datacenter-qubo/transfers.md) | A dual bound from energy conservation and a sweep across open transfer links | [Scenario margins](../ising-challenge2026-datacenter-qubo/results/extension/e7_certificate.csv) · [Peak limits](../ising-challenge2026-datacenter-qubo/results/extension/e9_prices.csv) · [Offline peak calculator](../ising-challenge2026-datacenter-qubo/results/extension/peak.html) |
| [Where should exact circuit simulation be spent?](../lxb-noise-adaptive-quantum-compiler/evaluation.md) | Local channel contraction and joint resource allocation | [Shared work](results/reinvest.csv) · [Time](results/timed_summary.csv) |
| [When should investment priorities change?](../simulation-challenge2026-a-energy-transition/priorities.md) | Integer lead times and separate supply floors | [Long delays](../simulation-challenge2026-a-energy-transition/results/extension/e11_priorities.csv) · [Price rules](../simulation-challenge2026-a-energy-transition/results/extension/e12_common.csv) · [Finer search](../simulation-challenge2026-a-energy-transition/results/extension/e13_panel.csv) |

## Starting evidence from the earlier archive

The eleven comparisons below use outputs committed in [810af25](https://github.com/langyao173/math-modeling-portfolio/commit/810af2593a56c97eb57264f438eb186be37855a7). They describe the earlier experiments. Later extensions above use additional calculations, new policies and, in several projects, new simulation inputs. [Archive code](replay.py) · [Tables](results)

## Statistical unit and target

**1. Pet forecasts.** What changes if the linear regression has seven annual observations instead of five? Match all 1,088 M4 demographic series on target year, method and horizon. At three years, adding two older observations reduces absolute percentage error for 513 series and increases it for 575. The 90th percentile rises from 24.28% to 25.18%. Empirical coverage of the nominal 95% OLS interval falls from 71.97% to 62.50%. These reference-class results give no estimate of the future pet populations themselves. [Paired window comparison](results/pets.csv) · [Input study](../apmcm2024-c-pet-industry)

**2. Microchannel response surfaces.** A held-out extreme factor level requires extrapolation along that axis. A held-out interior level permits interpolation. Weight each level by its number of predictions, giving 112 edge and 128 interior predictions per response and model. For pressure drop, nominal 95% interval coverage of the Matérn GPR falls from 75.78% in the interior to 45.54% on the edge. The cubic-trend model improves this to 85.94% and 64.29%. The remaining edge deficit matters even when point errors are small. Each grid point occurs in more than one holdout along different axes. The counts cannot be treated as independent trials. [Prediction-weighted coverage](results/chip.csv) · [Input study](../apmcm2026-b-chip-microchannel)

**3. World Cup probabilities.** The 2026 tournament accounts for 104 of 232 matches. Weighting matches equally favours the combined model over the four-feature refit by 0.00805 log-loss units per match. Weighting the three tournaments equally favours the refit by approximately 0.0042. The combined model has lower log loss than Elo in all three tournaments, by just 0.00077 in 2022. Removing 2022 reverses the refit's advantage over Elo. The omission calculation changes the evaluation weights only. Models are held fixed. [Six models and eight weightings](results/worldcup.csv) · [Match scores](../apmcm2026-llm-a-worldcup/results/extension/e2_match_level_predictions.csv)

**4. Beer chemistry, first round.** How much of the gain from adding style is shared across sensory attributes? Compare the chemistry fusion and the fusion with style on each of the ten secondary splits. Keep reference split 0 separate. Mean test R² improves on 31 of 50 targets, with ten gains in all ten splits. The fruity ester descriptor improves by 0.05876 on average. The floral ester descriptor declines by 0.03924, losing on all ten splits. These are the extremes of a descriptive scan. The splits overlap and do not support 50 independent claims. [All attributes](results/beer.csv) · [Input study](../mathorcup2026-bigdata-a-beer)

![Sensitivity to weighting, shortlist size, dispatch eligibility and style features](figures/comparisons.png)

## Fixed budgets and operational constraints

**5. Marketing uplift.** A model that improves a ranking across the entire targeting curve can still lose at a fixed budget. For each split and each of seven uplift methods, compare the signs of the Qini gain and the gain in incremental outcome share captured at the top 30%, each relative to the response rule. The signs conflict in 31/140 Hillstrom comparisons, 8/35 Lenta comparisons and 0/70 X5 comparisons. The seven methods share splits. These fractions describe decisions, with no independence assumption. [Method-level counts](results/campaigns.csv) · [Input study](../meituan2026-coupon-uplift)

**6. Credit stability.** Within each base model, compare the 17 variants on pooled AUC and worst-cohort CVaR of absolute changes. A variant is dominated if another is weakly better on both and strictly better on at least one. Six variants survive in each family. On the stronger base, clipping all changes at ±2 percentage points gives AUC 0.79736 and tail change 2.91 points, against 0.79620 and 6.35 for the gated ±1 rule. The mean event-linked update also moves from −0.408 to −0.055 points. Event responsiveness was not constrained by the two-objective screen. [All 34 choices](results/credit.csv) · [Input study](../fintechathon2026-credit-score-stability)

**7. Restocking.** Select among three online adaptation rates by the mean positive coverage shortfall below 90% over four validation environments, breaking ties by mean radius. This selects 0.02. Across four test environments its worst coverage is 89.92% at a mean radius of 129.56 mm. The submitted rule reaches 87.37% at 121.85 mm. The conservative worst-environment rule reaches 93.42% at 161.06 mm. The selection criterion was devised after the original study, so this is a retrospective comparison. [All rules](results/restocking.csv) · [Input study](../shuwei2026-c-restocking)

**8. Ride pooling.** A count of periods overstates how much dispatch value fits the device. At 8× demand, 256 vehicles and 60-second epochs, 10 of 117 periods fit the original joint spin and precision test. They contain 5.09% of the summed optimal period objectives and 3.48% of candidate assignments. At 300 seconds, none of the 24 periods in that fleet fits. These are eligibility shares for frozen period instances. They cannot predict the achieved value of a hardware policy that changes future vehicle locations. [All 20 settings](results/dispatch.csv) · [Input study](../qpool-quantum-ridepooling)

## Search and simulator sensitivity

**9. Data-centre scheduling.** How much does the best of eight runs exaggerate the typical result? For each cap and energy, retain the final record per seed and enumerate every subset of one, two, four or eight of the eight seeds. Score the best member against the corresponding exact optimum. Without the peak cap, the exact-objective search has a mean gap of 2.076% for one run, 0.930% for four and 0.390% for all eight. Only 35 of 70 four-seed subsets get within 1%. The exact objective is a classical diagnostic. These finite subsets overlap and cost different numbers of runs. [Subset enumeration](results/scheduling.csv) · [MILP reference](../ising-challenge2026-datacenter-qubo/results/extension/e1_full_exact.json)

**10. Quantum compilation.** Rank candidates by the stored scalar log-reliability proxy, preserving generation order for ties. For each circuit take the best exact score in the first k. One candidate matches the full-pool maximum on 53/57 circuits, two on 54/57, and four on 57/57 within 1e−10. The last calculation uses 228 exact evaluations versus 1,520. Eight circuits lack exact scores and are excluded explicitly. This measures potential savings in exact evaluations for these archived pools. It does not time the submitted selector or guarantee the same recall on larger circuits. [Budget curve](results/compiler.csv) · [All circuits](results/compiler_circuits.csv) · [Input study](../lxb-noise-adaptive-quantum-compiler)

**Does the shortlist transfer?** With one candidate, alternative orderings at an exact proxy tie can recover between 51 and 54 maxima. With three slots the count is always 56 and with four it is always 57. Now choose the smallest budget that works for every tie break on two suites and apply it to the third. The public and generated circuits together suggest three slots. On QASMBench that budget recovers 9 of 10 maxima. The omitted candidate for `qasmbench_qec_en_n5` costs 0.005019 in success probability. The two other held-out suites recover all their scored maxima with four slots. This retrospective split by suite shows why tuning the budget on all 57 can overstate transfer. [Suite-level results](results/compiler_transfer.csv)

**11. Energy transition.** Pair the policy and baseline for each of seven matching assumptions. The policy has lower remaining 2060 net CO₂ and lower cumulative unmet service in all seven pairs. Yet replacing native throughput with observed 2025 throughput and changing the long-term anchor moves 2060 emissions by −925.84 Mt in the baseline and +58.40 Mt under the policy. Changing only the pipeline gives −39.64 and −2.63 Mt. Transferring the baseline sensitivity to the policy would get the sign wrong. The seven cases are deterministic scenarios from one simulator. [Matched scenarios](results/energy.csv) · [Input study](../simulation-challenge2026-a-energy-transition)

## Reproduce

Run from the portfolio root. The first group uses only Python, NumPy and pandas. These scripts use the data and intermediate tables committed with this edition. They do not download contest material. The two pricing and energy certificates use the Python standard library.

```sh
python -m pip install numpy pandas
python reanalysis/trend.py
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
python reanalysis/replay.py
python reanalysis/verify.py
```

The peak calculation uses the Python standard library. The second command solves several complete schedules and can take several minutes.

~~~sh
python ising-challenge2026-datacenter-qubo/extension/e8_cut_sweep.py
python ising-challenge2026-datacenter-qubo/extension/e9_peak.py
python ising-challenge2026-datacenter-qubo/extension/e11_quote.py 32 --price 0.10
python ising-challenge2026-datacenter-qubo/extension/e11_calculator.py
~~~

For the first group the development environment used Python 3.13.5, NumPy 2.3.2 and pandas 2.3.1. The [microchannel certificates](microchannel.md#reproduce), [pilot comparisons](pilots.md#commands), [beer model](small_samples.md#two-tastings-for-a-new-beer-style), [credit batches](../fintechathon2026-credit-score-stability/thresholds.md#inputs) and [circuit pools](../lxb-noise-adaptive-quantum-compiler/evaluation.md#commands-and-scope) have separate regeneration commands. The heavier studies specify their own environments. The original competition papers and all earlier models remain in the corresponding project folders.

For the graphics and English papers, install Matplotlib, PyMuPDF and pdfLaTeX with Latin Modern. The figures were drawn with Matplotlib 3.10.5. Build the figures before compiling the papers.

```sh
python -m pip install matplotlib pymupdf
python reanalysis/figures.py
python reanalysis/decision_figures.py
python reanalysis/build_edition.py math-weekly2026-robot-deployment/paper/robot_deployment.pdf
python reanalysis/build_edition.py mathorcup2026-bigdata-a-beer/second_round/paper/beer_warnings.pdf
python reanalysis/build_edition.py orsc-grid-frequency-response/paper/grid_frequency.pdf
cd reanalysis
pdflatex -halt-on-error studies.tex
pdflatex -halt-on-error studies.tex
```

Each English research paper gives the competition model and evidence in Part I and the later decision study in Part II. The original submissions remain separate archival documents. The cross-project volume links directly to the methods. Rebuilding can change PDF metadata. New analysis code is [MIT licensed](LICENSE). New text and figures follow CC BY 4.0. Source data retain their original terms.
