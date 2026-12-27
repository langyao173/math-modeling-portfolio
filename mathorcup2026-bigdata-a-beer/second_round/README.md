# Beer quality warnings under a fixed review budget

**MathorCup 2026 · Big Data A · Second round**

[English research paper](paper/beer_warnings.pdf) · [Archived submission](paper/beer_warnings_zh.pdf) · [First round](../README.md) · [Review code](extension/review_budget.py) · [Rerun results](results/extension/rerun_main_summary.csv) · [Archived results](results/extension/refits/fixed010_archive_summary.csv)

[Stock and style partitions, pp. 23–26](../../reanalysis/decisions.pdf#page=23) · [All fourteen studies](../../reanalysis/collection.pdf)

A laboratory can review ten beers in a batch of 50. After 23 routine measurements per beer it has 25 more individual tests to allocate. Which sample and which assay should come next? We estimate the expected change in detections across the entire review list. A likely outlier may keep its place regardless of the result, while one informative test near the cutoff can change who gets a review.

**[Every whole-style partition](partitions.md)** · There are 1,362,350 ways to split 22 whole styles into five equal batches. Across this archive the highest mean comes from eugenol alone, with 13.97 detections versus 13.04 for sequential test selection. A lottery over six assay types is necessary and sufficient to guarantee five expected detections on every partition under the one-assay rule.

**[What to keep in stock](stock.md)** · A binary Gaussian model gives a sharp condition for fixing the order of tests. Across 30 fits, two kits each of three assay types preserve 74.34% of the information after one kit is lost. With one copy of all 47 types the worst remaining fraction is 39.21%. The [public-input programs](extension/stock.py) read the first-round workbook directly.

## Choose both the sample and the next measurement

[Policy](extension/acquire.py) · [Original partitions](results/extension/acquisition/original_summary.csv) · [Held-out styles](results/extension/acquisition/style_summary.csv) · [Measurements requested](results/extension/acquisition/original_fields.csv) · [Stopping at a price](results/extension/acquisition/stopping.csv)

For beer $i$, let $p_i$ be its current risk and $c_i$ the tenth largest risk **among the other 49 beers**. If measuring field $j$ would change the risk to $p'_{ij}$, the model's one-step gain is

$$
A_{ij}=\mathbb{E}[(p'_{ij}-c_i)_+\mid\text{observations}]-(p_i-c_i)_+.
$$

Removing the item leaves a fixed top-ten sum. Reinserting it adds only the positive excess over the last admitted score. This gives an immediate value for every possible request. The code uses a six-class Gaussian model with training-only rank transforms, partially pooled means and a shared covariance. Request the largest gain, update the posterior on that beer, recompute all cutoffs and repeat. Each beer allows at most three of the 47 additional fields. Unreturned measurements still count against the budget. [Equations E2 and E3 on page E-4](paper/beer_warnings.pdf#page=10) give the integral.

| Decision rule | Extra requests per 50 | Original folds | Styles kept together |
|---|---:|---:|---:|
| Routine 23 fields alone | 0 | 16.00 | 13.33 |
| Random requests, ten paths | 25 | 16.00 | 13.77 |
| Highest risk first | 25 | 17.67 | 14.67 |
| Closest to the cutoff | 25 | 19.00 | 16.33 |
| Freeze the initial priorities | 25 | 18.33 | 16.67 |
| Update after each request | 25 | **20.67** | **16.67** |
| Update after each request | 50 | 18.67 | 15.00 |
| All 70 fields on every beer | 2,350 | 21.33 | 18.00 |

![Hits as a function of measurement budget, with and without new styles](figures/extension/acquisition.png)

Each cell counts sensory flags among 50 reviews over **250 beers**, averaged over three partitions. Within each partition the five batches use separate training sets. The [second design](results/extension/acquisition/style_folds.csv) keeps each of the 22 styles in a single fold and uses only group sizes to form the folds. The full panel is a cost reference, outside the three-request constraint. Repetitions reuse beers.

The adaptive list gains 6.67 flags and loses 2.00 relative to the routine list on the original splits. At unseen styles a frozen ranking ties the adaptive one. More requests can reduce empirical hits even when the estimated gains are nonnegative. At an illustrative price of 0.005 expected flags per request, stop when the largest gain falls to the price or below, up to 100 requests per batch. This uses 105.67 requests per 250 beers for 20.67 flags on the original splits, compared with 125 requests for the same average count. Under held-out styles it uses 96.33 requests and finds 15.33 flags. The price ignores assay-specific laboratory costs. The budget scan is exploratory.

## Can the laboratory send five requests at once?

Testing five samples at once reduces the number of waits for results from 25 to five. If a round must use one assay, propose five beers for each assay and compare the value of the proposed sets. This detects 20.33 flags on the original partitions and 15.33 on held-out styles. The sequential method gives 16.67 on the latter. Labour time and reagent prices were unavailable.

[Derivation, pp. E-6 and E-7](paper/beer_warnings.pdf#page=12) · [Parallel requests](extension/plates.py) · [Action paths](results/extension/acquisition/plates.csv) · [Scoring](extension/plate_scores.py) · [Batch outcomes](results/extension/acquisition/plate_batches.csv) · [Repetition totals](results/extension/acquisition/plate_totals.csv)

All rules make 25 extra requests per batch and keep at most three per beer. A round commits all requests before observing any results, with at most one request per beer in that round. Thus the 25 simultaneous requests differ from the frozen queue, which may send several requests to one beer.

Suppose other pending assays give random posterior scores, while the proposed beer still has score $p_i$. Let $N_{-i}(t)$ count other scores above $t$ once all outstanding results arrive. The top $k$ sum is the integral of the number of scores above $t$ capped at $k$. The expected value of adding a request whose eventual score is $Q_i$ is therefore

$$
\int_0^1 [\Pr(Q_i>t)-\mathbf 1\{p_i>t\}]\Pr(N_{-i}(t)<k)\,dt.
$$

This assumes independent returns across beers conditional on the fitted model and the observations. Compute the count distribution by multiplying Bernoulli generating polynomials at each threshold. Removing a fixed candidate changes the deterministic count by either zero or one, so the code reuses just two cumulative integrals for every proposed test. Linear interpolation between score atoms is exact for the discrete predictive law. The law itself uses the 181-point approximation to the continuous mixture.

The mixed-field rule adds tests greedily by their marginal gains. The single-field rule compares one five-beer proposal per field. Each proposal takes that field's five best individual gains. The joint criterion sums conditional marginal gains on the tentative plate. These telescope to its modelled total value. Neither rule explores all sets or all future rounds.

![Three repetitions at fixed measurement and review counts](figures/extension/plates.png)

The circles use the three existing partitions, with ties overlapping. Diamonds denote means. At five mixed rounds the joint rule records 20, 22 and 21 flags on the original splits, compared with 19, 22 and 21 when waiting for every result. Under style separation it records 16, 12 and 15, compared with 18, 15 and 17. These are paired sensitivity comparisons using the same beers.

## Is the fixed set of 70 unusual?

The competition model scores 99 common random panels of 70 fields, then 99 more panels matched for pre-existing blanks on each beer. The matched design retains the same eight partially observed fields and draws 62 complete ones. At 25 reviews only one of the 198 panels exceeds the paper's set. At 50 reviews **40 of 99** unrestricted and **31 of 99** matched panels exceed it. This comparison uses the refitted competition model. The sequential policy above has its own posterior and its own routine-panel baseline.

![Common panels, matched availability and the role of review capacity](figures/extension/panels.png)

[Unrestricted panels](results/extension/panel_summary.csv) · [Matched panels](results/extension/matched_panel_summary.csv) · [All 750 scores per panel](extension/matched/panel_scores.csv)

## From sensory predictions to a review queue

The paper constructs synthetic full-strength counterparts for low/no-alcohol beers. Its screen identifies 49 chemical shifts and nine robust sensory differences. Neither the matches nor the decomposition establish causal effects of a brewing intervention. A separate model uses fold-specific correlation estimates, conditional completion, three prediction branches and calibration under masked inputs. The organisers' full correlation matrix would leak information into held-out folds.

The extension ranks held-out scores within each fold. Each repeat covers 250 beers and 59 positives. A positive means a raw mean of at least 1.5 on any of five designated panel descriptors. This is a sensory flag. It gives no safety determination. The table averages three repeats, with three random masks per missingness rate within each fold.

| Measurements available | Flags found in 50 reviews | Rerun | Archived review slots replaced | Mean lost / gained flags vs unmasked |
|---|---:|---:|---:|---:|
| No additional mask | 20.67 | 20.33 | 0% | 0 / 0 |
| 30% randomly masked | 19.67 | 19.56 | 18.2% | 3.56 / 2.56 |
| 50% randomly masked | 19.00 | 19.78 | 24.9% | 4.67 / 3.00 |
| 70% randomly masked | 17.78 | 17.78 | 33.6% | 6.78 / 3.89 |
| Fixed panel of 70 | 19.00 | 18.67 | 28.0% | 4.33 / 2.67 |
| Routine panel of 23 | 17.33 | 16.67 | 48.0% | 8.67 / 5.33 |

Random selection would find 11.8 positives in expectation. The two rows involving 70 leave roughly the same number of assays. The fixed panel finds more flags at this budget, though the ordering can change at other budgets. The [full table](results/extension/screening.csv) includes five review capacities, three further block masks, repeat ranges and worst/best tie breaking at the review threshold. The repeated splits share the same 250 beers.

![Mean hits and review-list turnover at different capacities](figures/extension/review.png)

### Offline replay

From this folder, with Python 3, NumPy and pandas installed, run

```sh
python extension/review_budget.py
python extension/compare_panels.py
python extension/rankings.py
python extension/plate_scores.py
python extension/stop.py
```

[Archived scores](extension/risks.csv) and [fresh scores](extension/risks_rerun.csv) contain a row per item per repeat, an event indicator and fifteen held-out score columns. Item numbers are zero-based positions. The decision script verifies fold sizes, matched outcomes and the accounting identity for entries and exits. For a particular decision, follow [one fold](results/extension/batches.csv) to [one repetition](results/extension/repeats.csv) and then to the [rerun summary](results/extension/rerun_screening.csv). No models, credentials or downloads are required.

### Training and provenance

* The [original report](paper/beer_warnings_zh.pdf) contains 149 pages. The English edition includes seven extension pages, E-1 to E-7. The XeLaTeX sources, table inputs and figures are in the [paper source](paper/main.tex) and its directory. Install TeX Gyre Termes and the Noto Serif and Sans CJK SC OTF fonts. Make [NotoSansMonoCJKsc-Regular.otf](https://github.com/notofonts/noto-cjk/tree/main/Sans/Mono) available to XeTeX, for example in `paper/`. Compile `main.tex` twice with XeLaTeX. Pagination can differ from the submitted PDF.
* The [competition pipeline](run_all.py) uses 250 beers, 231 chemistry fields and 50 attributes. The summary statistic in the abstract uses a 40-attribute subset. The original split file is [contract/folds.csv](contract/folds.csv). Unlike the first round, this study holds out one fold of 50 at a time. Cross-round scores should not be ranked directly.
* Obtain the [competition inputs](https://www.mathorcup.org/detail/2498) independently. Put `1.csv`, `2.csv`, `3.xlsx`, `4.csv`, `5.csv`, `6.csv`, `7.csv` and `8.xlsx` under `data/附件/`. The input stage checks the [archived hashes](contract/data_contract.json). Field metadata and the identifier mapping are supplied. No official workbooks are included.
* The anonymised panel ratings are from Schreurs et al., [Data from Predicting and improving complex beer flavor through machine learning](https://doi.org/10.5281/zenodo.23624915), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [authors, file digests and mapping provenance](data/public/PUBLIC_DATA_PROVENANCE.json). The mapping links anonymised identifiers to the competition ordering.
* The foundation-model comparison uses [archived outputs](q2/pretrained/fm_results.npz). The optional GPU procedure is described in [q2_fm_run.py](code/q2_fm_run.py). It is separate from the CPU replay and was not run again for this update.

Run training in a fresh working copy. The competition scripts write directly into `q1/`, `q2/` and `paper/` and reuse completed prediction files. Start with an empty `q2/pred/` for a fresh fit.

```sh
python -m pip install -r requirements.txt
python run_all.py inputs q2main
python extension/export_risks.py
```

The last command exports `q2/risks_local.csv` without changing the archived or rerun tables. The optional stages `q1`, `q2abl`, `ceiling`, `q2post`, `demo`, `assets`, `figs`, `export` and `repro` implement the paper's additional analyses and reporting.

After the inputs stage, the following commands train the common-panel and acquisition studies. The local commands write under `q2/` and the offline commands above read the released scores.

~~~sh
python extension/fit_panels.py
python extension/compare_panels.py --local
python extension/acquire.py
python extension/rankings.py --local
python extension/plates.py
python extension/plate_scores.py --local
~~~

### Training environments and calibration

The main rerun used all three repetitions, five outer folds per repetition and the original masks, with seed `1000 * repetition + fold` for model fitting. It used Windows, Python 3.13.5, the [pinned packages](requirements.txt) and one BLAS thread per process. The competition environment recorded Python 3.13.18. The fresh [per-repeat metrics](results/extension/rerun_main_metrics_by_rep.csv) and [summary](results/extension/rerun_main_summary.csv) sit alongside the [archived summary](q2/main_summary.csv).

With no added mask, mean R² across 40 targets moved from 0.24958 to 0.25025. AUC moved from 0.65115 to 0.65080. Average absolute change over 11,250 paired risk scores was 0.00749. In the separate first-fold check with imputation baselines, some prediction-set memberships changed. In the first question's 20 CSV and four JSON comparisons, two CSVs had numeric discrepancies (`shift_table.csv` and `consumer_gap.csv`). The same 49 compounds and nine sensory descriptors passed the respective screens. The [comparison report](results/extension/check.json) records the differences. No cause was isolated and no tolerance was relaxed in the competition sources.

[Additional fits](results/extension/refits/main1_summary.csv) · [Repeat within one environment](results/extension/within_environment.json). In the refit's highest unmasked risk bin, predicted and observed proportions are 0.4704 and 0.3733. Their gap exceeds 0.08. The original manuscript macro generator (`python run_all.py assets`) stops at this assertion in [make_paper_assets.py](code/make_paper_assets.py). The competition PDF and saved macros retain their original values. The acquisition and panel studies run without the generator.

[MIT](LICENSE) applies to the new code under `extension/`. The new written analysis and its figures are CC BY 4.0. The original competition materials are shared for inspection and reproduction subject to the [competition rules](https://mathorcup.org/detail/2495), including the shared rights of organisers and entrants. This folder grants no additional licence over other rightsholders' contributions.
