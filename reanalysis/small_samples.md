# How much of a small sample should carry over?

How much weight should a forecaster give a recent trend or two samples of an unfamiliar beer style? Under absolute percentage loss the trend coefficient is a weighted median. Under squared loss the correction for two tastings depends on the sampling variance of their mean.

![Extrapolation errors under three histories and the effect of two tastings for each of 50 attributes](figures/small_samples.png)

In A, each marker averages three forecast horizons and all series in the group. In B, changes are relative to chemistry alone. Negative bars indicate a reduction in loss.

## When a trend turns

[Model and evaluation](trend.py) · [Weights by fold](results/trend_weights.csv) · [All methods](results/trend_scores.csv) · [By pattern](results/trend_patterns.csv) · [Individual paths](results/trend_paths.csv)

Split seven annual observations into the first two changes and the last four. If the slopes disagree in sign or one is zero, the fit across all 1,088 series retains **11.5%** of the recent slope. For slowing and accelerating slopes with unchanged direction, the fitted shares are **61.1% and 61.6%**. Here a reversal matters more than a change in speed.

The [pet-industry study](../apmcm2024-c-pet-industry) contains paired five- and seven-observation forecasts on the same 1,088 M4 demographic series. Write $x$ for the last level, and $d_5,d_7$ for endpoint drifts per year over the last four and six increments. The early two-increment slope is $(6d_7-4d_5)/2$. We classify a series by the sign of its product with $d_5$, then compare magnitudes for series with a positive product. This classification uses all seven past levels even when projecting the five-point drift.

For horizon $h=1,2,3$ let $D_h=\max(0,x+hd_5)-x$ and predict $x+\alpha D_h$. For a positive realised level $y_h$ and nonzero $D_h$,

$$
\frac{|y_h-x-\alpha D_h|}{y_h}
=\frac{|D_h|}{y_h}\left|\frac{y_h-x}{D_h}-\alpha\right|.
$$

Terms with zero offset are constant. A weighted median of the ratios with weights $|D_h|/y_h$ minimises the pooled loss. Clip it to $[0,1]$. This yields one estimate per pattern using just the training series. A pooled control removes the classification step.

| Forecast | One year | Two years | Three years | Mean | Three-year paths covered |
|---|---:|---:|---:|---:|---:|
| Last value | 6.20% | 8.43% | 10.47% | 8.37% | 89.98% |
| Full five-point drift | 6.36% | 8.84% | 10.96% | 8.72% | 90.99% |
| Shared five-point weight | 6.01% | 8.03% | 9.67% | 7.91% | 90.35% |
| Five-point weight by pattern | 6.05% | 7.98% | **9.46%** | 7.83% | 89.98% |
| Shared seven-point weight | 6.01% | 7.87% | 9.61% | 7.83% | 89.98% |
| Archived ARIMA | 6.00% | 7.79% | 9.75% | 7.85% | 90.63% |

Use a permutation of series IDs with seed 20261227. In each of five rotations, three folds fit weights, one calibrates the path band and one measures performance. Compute the maximum of $|y_h-\hat y_h|/(x\sqrt h)$ along each calibration path, then take order statistic $\lceil .9(n+1)\rceil$ for a band around all three forecasts. The coverage column counts complete paths inside their bands. The design measures transfer between series. It assumes exchangeability for a nominal coverage interpretation and gives no such guarantee for a specific country.

Most of the difference versus full short drift occurs in the 373 turning or flat paths, where mean absolute percentage error falls from 10.28% to 8.42%. Against a single learned seven-point weight the overall mean is effectively tied. The [2025-origin illustrations for China](results/trend_china.csv) apply the full-data weights to the paper's rounded series. They are extrapolations without observed future labels in this experiment.

## Two tastings for a new beer style

[First-round paper](../mathorcup2026-bigdata-a-beer) · [Algorithm](../mathorcup2026-bigdata-a-beer/extension/e4_new_style.py) · [Scores](../mathorcup2026-bigdata-a-beer/results/extension/e4_summary.csv) · [Fitted correction factors](../mathorcup2026-bigdata-a-beer/results/extension/e4_coefficients.csv)

A chemical model trained without the target style can be corrected by tasting two other beers from that style. Applying the entire average error risks overcorrection. Attribute-specific shrinkage improves the average score for **17 of 22 styles** and **42 of 50 attributes**. Alcohol sensation has the largest reduction in standardised mean square error. Floral ester and t2n still deteriorate slightly.

Hold out each of 22 styles in turn. A multi-output Extra Trees regressor uses 231 chemical variables to predict 50 sensory attributes. Median imputation and label standardisation use the training styles only. Each fit has 500 trees, 30% candidate features, at least two samples per leaf and random state 0. Within the training data, five group folds generate residuals on styles excluded from the corresponding fit. These residuals determine a coefficient for each attribute and panel size. The test style influences the adjustment only through the other beers actually tasted.

For one attribute let $r_i=y_i-\hat y_i$. Sample a uniform subset $S$ of $k$ of the $N$ **other** beers of the same style. Add $\alpha\bar r_S$ to the chemistry forecast. With mean $\mu_{-i}$ and population variance $V_{-i}$ of those other residuals, sampling without replacement gives

$$
\mathbb E_S[(r_i-\alpha\bar r_S)^2]
=(r_i-\alpha\mu_{-i})^2+
\alpha^2\frac{N-k}{k(N-1)}V_{-i}.
$$

This evaluates every possible choice of tasters' samples with equal probability. Minimising the sum across eligible training targets gives

$$
\hat\alpha=\operatorname{clip}_{[0,1]}
\frac{\sum_i r_i\mu_{-i}}
{\sum_i \big(\mu_{-i}^2+V_{-i}(N_i-k)/[k(N_i-1)]\big)}.
$$

The variance term explains why a noisy two-beer offset should be attenuated even when style effects are present. The conditional calculation is exact given the fitted models and the observed beers. Its deployment interpretation is a random panel and a target outside the panel.

| Rule | One tasting | Two tastings | Four tastings |
|---|---:|---:|---:|
| Chemistry alone | 0.8614 | 0.8614 | 0.8423 |
| Full residual offset | 1.4722 | 1.1041 | 0.9040 |
| Fixed weight $k/(1+k)$ | 0.9514 | 0.9136 | 0.8437 |
| Learned attribute weights | **0.8443** | **0.8316** | **0.7986** |
| Eligible beers / styles | 250 / 22 | 250 / 22 | 243 / 20 |

Cells average squared errors divided by each attribute's training variance, with equal weight per eligible target. At two tastings, using only the tastings gives 1.1994. With equal style weights, the learned correction yields 0.8739 versus 0.9145 for chemistry alone. Four tastings require at least five beers in a style, so compare rules within each column. The [style](../mathorcup2026-bigdata-a-beer/results/extension/e4_styles.csv) and [attribute](../mathorcup2026-bigdata-a-beer/results/extension/e4_attributes.csv) tables preserve the heterogeneity.

Run `python reanalysis/trend.py` and `python mathorcup2026-bigdata-a-beer/extension/e4_new_style.py` from the portfolio root. The second command needs the [supplementary workbook](../mathorcup2026-bigdata-a-beer/README.md), scikit-learn and openpyxl in addition to NumPy and pandas. The [second round](../mathorcup2026-bigdata-a-beer/second_round) asks a different question about which chemical measurement to request next.
