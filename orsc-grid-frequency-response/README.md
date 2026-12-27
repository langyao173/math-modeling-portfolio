# Combining scheduled storage dispatch with delayed feedback

**Operations Research Society of China · 2025 data-driven competition · Graduate open problem**

[Research paper](paper/grid_frequency.pdf) · [Archived submission](paper/grid_frequency_zh.pdf) · [Controller](extension/feedback.py) · [Periods](results/extension/by_period.csv) · [Totals](results/extension/overall.csv)

[Actuator availability, pp. 14–15](../reanalysis/decisions.pdf#page=14) · [All fourteen studies](../reanalysis/collection.pdf)

**[When must a storage controller be available?](availability.md)** A forecast across the clock hour reduces violations from 4,780 to 3,127 minutes. Even with access restricted to 30 minutes, a start chosen on history beats a physical lower bound for a window starting on the hour at all three simulated gains.

How much of an hourly storage plan should survive the next minute’s frequency reading? In four successive 90-day periods, both German series and the French series always select 75% plan weight. The British series always selects 25%. The choice uses past performance. Forecast and physical constraints then modify the blend, so these weights differ from the realised shares of dispatch.

At the reference response gain the deadband droop rule yields 6,794 violation minutes. A fixed equal blend gives 4,260 and historical selection gives 3,761. A lower-effort alternative gives 6,616 minutes while using 10.8% less absolute input than droop. Each threshold is the training 99.5th percentile of absolute deviation. These simulations cannot establish incident rates or financial savings on a live grid.

## Reserving effort for the minutes that matter

A limit on past average effort still allows overspending within an hour. We give the controller 4.5 units of effort per hour, credited minute by minute, with a two-hour balance limit. Each action leaves enough credit for a gradual return to zero. Soft thresholding shrinks small proposals. The forecast interval can still trigger action when the risk of a violation is high.

At reference gain, the fixed penalty reduces violation minutes from **8,192 to 5,375** and absolute effort from about 161,800 to 136,100 under the same budget. All 24 comparisons improve in violation minutes. Relaxing the penalty as credit accumulates saves another 472 minutes at the cost of about 65,400 additional effort units. Effort is measured in normalised inputs.

![Effort budgets and paired reductions for 24 periods](figures/extension/effort.png)

[Derivation, pp. E-5 and E-6](paper/grid_frequency.pdf#page=11) · [Control code](extension/feedback.py) · [Experiment](extension/effort_budget.py) · [History used to choose the settings](results/extension/effort_training.csv) · [All test blocks](results/extension/effort_periods.csv) · [Totals](results/extension/effort_summary.csv)

For hourly allowance $B$, earn $B/60$ per minute up to a balance of $2B$. Every connected stretch starts at zero. Reserve the effort to ramp the new action back to zero even without another credit. A proposed input of magnitude $v$ needs at least $\sum_{j\ge 0}(v-jr)_+$ units including this minute, where $r$ is the ramp limit. This gives an admissible interval by inverting a piecewise linear function. The resulting bound holds for every prefix of the input sequence.

At the start of each period, choose a plan share of 0, 0.25, 0.5 or 0.75 and a soft threshold of 0.1, 0.2, 0.4 or 0.8. Select within each family by worst historical violation minutes across gains, then mean minutes and effort. The variable threshold scales the selected penalty by the unfilled fraction of the credit balance. Each entry below is the total number of out-of-band minutes in 50,166 simulated hours at gain 14. The four allowances define a sensitivity study.

| Units earned per hour | Droop | Blend without shrinkage | Fixed penalty | Variable penalty | Select across families |
|---:|---:|---:|---:|---:|---:|
| 1.5 | 11,109 | 10,962 | 7,973 | 7,732 | 7,826 |
| 3 | 9,501 | 9,217 | 6,219 | 5,800 | 5,809 |
| 4.5 | 8,192 | 6,919 | 5,375 | 4,903 | 4,980 |
| 6 | 7,362 | 5,479 | 4,664 | 4,374 | 4,427 |

## Which disturbance will still need correction in two minutes?

The last command has yet to move the observation. Responding to the current deviation can repeat that action. A second clue is the newest one-minute forecast error. Its fitted effect on the two-minute forecast ranges from −0.236 to 0.298 over 24 settings. Subtract the expected contribution of past commands before estimating how much of the error will persist.

Hold the historical choice of plan weight and penalty fixed. Every arm already accounts for the pending input in the forecast interval. The second arm also adjusts the droop proposal. The third uses the latest error to adjust the forecast interval alone. The fourth corrects both the forecast and the proposal. All rows use a balance-dependent penalty, 4.5 units per hour and the same 50,166 hours.

| Rule | Violation minutes, gain 7 | Gain 14 | Gain 28 | Effort at 14, thousands |
|---|---:|---:|---:|---:|
| Reference | 7,565 | 4,903 | 3,089 | 201.43 |
| Pending input in proposal | 7,564 | 4,909 | 3,101 | 199.58 |
| Innovation in interval | 7,529 | 4,850 | 3,065 | 201.43 |
| Both changes | 7,539 | 4,780 | 3,013 | 196.22 |
| Choose among the four on historical data | 7,529 | 4,820 | 3,054 | 201.43 |

At the reference gain, the individual effects sum to a reduction of 47 minutes. Applying both changes saves 123. The additional 76 minutes include the interaction in the proposal and the path of future states. Fourteen periods improve, seven worsen, and three tie. The British record contributes 88 minutes of the net reduction. With the variable penalty the combined rule reduces violations in all twelve budget–gain totals, which reuse the same records.

[Derivation](paper/grid_frequency.pdf) · [Experiment](extension/innovation.py) · [Selections](results/extension/innovation_selection.csv) · [By period](results/extension/innovation_periods.csv) · [Summary](results/extension/innovation_summary.csv)

A separate [two-by-two experiment](extension/response_range.py) keeps the original schedule and penalty choices. The first option counts credit earned during a ramp to zero. The second intersects the forecast intervals for gains 7 and 28, which also covers every intermediate gain before physical projection. With the fixed penalty, budget 4.5 and actual gain 14, the violation counts are 5,375 for the reference, 5,377 for credit recovery, 5,433 for the gain interval and 5,438 with both. A tighter single-step forecast requirement can increase later violations. [By period](results/extension/range_periods.csv) · [Totals](results/extension/range_summary.csv)

## How much of a plan should survive a new observation?

![Violations by record and total effort at the reference response gain](figures/extension/control.png)

The [competition study](paper/grid_frequency_zh.pdf) links frequency risk, forecasting, response, capacity and investment. The new experiment considers every eligible hour, including quiet ones. An offline scheduler uses the 30 historical paths at the same clock hour with the closest initial deviation. It penalises level, rate of change, control effort, ramping and storage variation. It also penalises the six paths with the largest uncontrolled excursions. This scheduled input and a deadband droop proposal can disagree.

1. Mix both proposals and add a restoring term for the state of charge. An input at minute $t$ first affects the observation at $t+2$.
2. Estimate the 5th and 95th percentiles of the two-minute disturbance at each minute of the hour using the training period. Project the proposal onto the action interval that puts these endpoints inside the band. If the interval is inverted, take its midpoint.
3. Enforce power, ramp and storage constraints, including the energy needed to brake to zero. With ramp $r=0.35$ and action magnitude $v\le 1$, this requires $B(v)=\max_{k=1,2,3}\{kv-rk(k-1)/2\}$. The derivation and efficiency factors appear on page E-1. The physical bounds take precedence.
4. Select one of nine active rules per series and period by minimising the largest validation violation count over gains 7, 14 and 28. Resolve ties by mean violations, then effort. The limited version admits only rules with mean validation effort at most that of droop. Test gain is unknown to both selectors.

In each 395-day pre-test interval the first 335 days train the selection models and the last 60 days compare policies. The parameter refit uses the first 365 days, with a 30-day gap before the 90-day test. Earlier windows cannot straddle the selection or test boundary. The four test blocks per source are disjoint. Each complete hour requires 61 readings, contributes 60 outcomes and carries its state to the next eligible adjacent hour within the block. A gap restarts the simulation.

| Rule | Violations at gain 7 | Gain 14 | Gain 28 | Absolute input at 14, thousands |
|---|---:|---:|---:|---:|
| No response | 13,038 | 13,038 | 13,038 | 0 |
| Hourly plan | 7,708 | 6,976 | 25,060 | 566.4 |
| Deadband droop | 8,283 | 6,794 | 6,352 | 226.5 |
| Projected 50/50 mix | 6,772 | 4,260 | 2,905 | 346.1 |
| Selected with effort limit | 8,318 | 6,616 | 5,869 | 202.1 |
| Selected without effort limit | 6,167 | 3,761 | 2,881 | 355.3 |

All rows cover the same **50,166 hours**. The unrestricted selector uses 56.9% more absolute input than droop at reference gain. It beats droop in 19 of the 24 source-period comparisons and ties in five. A 50/50 projected mix accounts for 2,534 of the 3,033 minutes saved. Selecting the rule accounts for the remaining 499. The limited version loses by 35 minutes at the weakest gain.

This is a simulation of a specified response model. Passive frequency measurements cannot identify the physical response gain. The schedule assumes separate observation of the contemporaneous uncontrolled baseline at each hour boundary. Quantile bands have no conditional coverage guarantee. Series can share a synchronous area and the fitting periods overlap. The exploratory continuous design follows an earlier [hourly reset experiment](results/extension/chronological.csv) in which a 30-day selection period had no eligible hour in one series.

## Data and calculations

With NumPy and pandas, run `python extension/review.py` here to calculate the table from [the last period](results/extension/feedback.csv) and [three earlier periods](results/extension/rolling.csv). The retained [day-level observations](results/extension/feedback_days.csv) cover the last period. The selected rules are in [policy.csv](results/extension/policy.csv) and [rolling_choices.csv](results/extension/rolling_choices.csv).

To compute the controls from historical measurements, work in a separate copy. The following inputs go under `data/raw/`. The [six source windows](extension/sources.csv) specify inclusive bounds, observed minutes and hashes. For each source hash the concatenation of ordered timestamps in integer nanoseconds and mean frequency deviations in float64 mHz, both little-endian. Timestamps retain the source conventions. Coincident minutes are averaged within a source.

| Input | Local path under `data/raw/` | Used records |
|---|---|---|
| [Preprocessed European frequency records](https://zenodo.org/records/3744121) | `zenodo_preprocessed_frequency/Data_cleansed.zip` | TransnetBW, National Grid and Fingrid, 2017–2019 |
| [Netztransparenz](https://www.netztransparenz.de/de-de/Regelenergie/Daten-Regelreserve/Sek%C3%BCndliche-Daten) | `netztransparenz_frequency/YYYY_frequenz.zip` | 2020–2022 |
| [Fingrid frequency](https://data.fingrid.fi/en/datasets/339) | `fingrid_frequency/YYYY-MM.7z` | March 2024 to March 2026 |
| [Lauinger, Vuille and Kuhn, storage data](https://zenodo.org/records/10887024) | `rte_frequency_storage/delta_10s.h5` | 2017–2019 |

`python scripts/download_assets.py --manifest-only zenodo_preprocessed netztransparenz fingrid rte` requests the providers' current file listings. Removing `--manifest-only` downloads the full groups, including additional years and files. These are large external archives. The selected workflow below needs only the files above, an installation of `tar` that can read 7z (bsdtar on the study machine) and the [Python dependencies](requirements.txt).

~~~sh
python -m pip install -r requirements.txt
python extension/build_inputs.py
python extension/chronological.py data/selected
python extension/feedback.py data/selected
python extension/rolling.py data/selected
python extension/effort_budget.py data/selected
python extension/response_range.py data/selected
python extension/innovation.py data/selected
python extension/review.py
~~~

The French upstream construction in `build_delta_10s.rar` defines $\Delta=(f-50)/0.2$. We convert it to $200\Delta$ mHz and retain the provider's imputations. The competition importer treated this series as Hz. The [single-period comparison](results/extension/historical_scale_fr.csv) records the effect of the former fivefold scale. The input HDF5 has MD5 `32848a20f70939fbd830dbd3a8d12bc9`.

## Competition archive

The competition tables in `results/` and [44 pages](paper/grid_frequency_zh.pdf) retain the original scale and the original event study. For instance, averaging over 500 selected events with positive denominators gives a 33.79% reduction. If a missing forecast match means no intervention, that event mean is 12.83%. The [593 event records](results/extension/events.csv) include 426 without a match. Time coverage is one possible reason. Both calculations use events selected with hindsight, so their percentages cannot be compared directly with the continuous study.

The optional historical pipeline also uses NESO, the Power Grid Frequency Database, OPSD and RTE market files. The following paths write new results and rebuild the processed directory. Run them only in a separate working copy with the full source archives. The explicit `--archived-scale` flag recreates the former units solely for historical comparison. Omit it for the corrected importer.

~~~sh
python scripts/download_assets.py --manifest-only all
python scripts/download_assets.py all
python scripts/build_integrated_parts.py --archived-scale
python scripts/problem1_frequency_risk.py
python scripts/problem2_risk_forecasting.py
python scripts/problem3_frequency_response_optimization.py --scenario-count 30 --trigger-max-events 120 --sensitivity-events 36
python scripts/problem4_capacity_planning.py
python scripts/problem5_integrated_decision.py
python extension/event_replay.py results
~~~

The [event script](extension/event_replay.py) needs the forecast and trajectory files produced by those stages. The repository includes their resulting tables. The changing upstream snapshots can affect the historical pipeline. Code is [MIT licensed](LICENSE). Author-created text and figures follow CC BY 4.0. Data providers retain their terms.
