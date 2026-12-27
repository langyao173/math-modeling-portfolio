# Reproducing the deployment decision

The same input and seeds can produce the same purchase recommendation with different evolutionary archives. This note treats those as separate claims. The decision problems and the coefficient checks in [the outage study](README.md) are independent of the evolutionary search.

## Three records

| Quantity | [Competition](results/q3_summary.json) | [Local packages](results/replay/q3_summary.json) | [Pinned packages](results/replay_pinned/q3_summary.json) |
|---|---:|---:|---:|
| Recommended units | 37 | 37 | 37 |
| Recommended NPV, ten thousand CNY | 8602.040699 | 8602.040699 | 8602.040699 |
| Exact three-objective frontier | 1,672 | 1,672 | 1,672 |
| Merged evolutionary candidates before adding exact points | 2,810 | 2,833 | 2,810 |
| Final four-objective archive | 2,859 | 2,884 | 2,859 |
| Four-objective vectors also in the competition archive | 2,859 | 2,511 | 2,859 |
| Four-dimensional hypervolume | 0.632984470 | 0.632984037 | 0.632984470 |
| Certification workers | 2 | 8 | 8 |

The 36 × 48 integer allocations from `q3_plan_N.npy` are identical. The sparse [competition](results/q3_plan_N.csv), [local](results/replay/q3_plan_N.csv) and [pinned](results/replay_pinned/q3_plan_N.csv) copies use zero-based site and product indices and omit zeros. All columns and rows of the exact-frontier CSV agree. The four-dimensional comparison uses the four objective columns as exported to six decimal places. After matching on those columns, the pinned replay agrees on all other non-ID columns as well. The row numbers of 507 solutions change. An objective tuple does not identify a unique allocation.

The algorithm checks the efficiency of individual candidates by integer optimisation. The four-dimensional archive need not contain every efficient point. A close hypervolume alone does not imply identical sets. The [verification script](../reanalysis/verify.py) checks the intersections and decision tables independently.

## Conditions

Both replays used Windows, Python 3.13.5, the corrected workbook identified in the [input instructions](README.md#rebuild-from-the-competition-inputs) and the original seeds 20261127 through 20261136. BLAS, MKL, OpenMP and NumExpr thread limits were set to one per process. The certification stage independently uses up to eight workers.

| Package | Local | Pinned |
|---|---|---|
| NumPy | 2.3.2 | 2.5.3 |
| pandas | 2.3.1 | 3.0.5 |
| SciPy | 1.15.3 | 1.18.1 |
| scikit-learn | 1.6.1 | 1.9.1 |
| pymoo | 0.6.1.6 | 0.6.2 |
| Matplotlib | 3.10.5 | 3.11.2 |
| openpyxl | 3.1.5 | 3.1.5 |

In the local environment `s3_optimize.py` wrote the declared results and its final runtime, but its process did not exit. It was stopped after more than five minutes with no further output. The remaining 21 stages were run separately in the original order. This run has no successful end-to-end exit status. The pinned run of `python code/s3_optimize.py` exited normally. More than one package changed, so this comparison cannot identify which change caused either difference.

The original sharing scenario and the local replay both use 27 units with a 10.096% gain over the unshared recommendation. In the nine-scenario procurement tree, the recourse and expected-value policies both give 8642.766477, and perfect information gives 8648.498941 in ten thousand CNY. A zero value of the stochastic solution here is specific to this tree. [Sharing](results/replay/q3_sharing.json) · [Stochastic tree](results/replay/q4_sp_summary.json)

The pinned end-to-end run of `python code/run_all.py` finished all 26 steps in 2,252 seconds on this machine. The three- and four-objective CSVs were byte-identical to the pinned optimisation-only replay. The [sharing calculation](results/replay_pinned/q3_sharing.json) agreed with the competition copy. In [the stochastic run](results/replay_pinned/q4_sp_summary.json) only two sensitivity figures differed, by less than 4 × 10⁻¹² each in the reported monetary units.
