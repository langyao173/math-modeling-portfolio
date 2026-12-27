# Which two beers should a panel taste?

[First-round study](README.md) · [Two-tasting estimator](../reanalysis/small_samples.md#two-tastings-for-a-new-beer-style) · [Pair assignments](results/extension/pairing/partners_81.csv) · [81-rating cards](results/extension/pairing/card_81.csv) · [All budgets](results/extension/pairing/joint.csv)

Give each beer in a new style the same chance of being tasted. Can the choice of its partner save sensory work? On 22 held-out styles, a learned rule uses **81 individual attribute ratings on two beers** and scores 0.830804. Uniformly choosing a pair and rating all 50 attributes on both scores 0.831643. These are mean squared prediction errors on the untouched beers, standardised by the training variance of each attribute. Both policies open two beers. A rating here means one recorded panel value for one attribute on one beer. The data do not establish the time or financial cost of collecting it.

![Pair selection at each rating budget and sensitivity to dropping one style](../reanalysis/figures/panel_pairs.png)

At 77 ratings the average first beats the complete random pair, by only 0.000008. **81** is the smallest budget from which the advantage persists at every larger budget even after deleting any single style from the final average with the fits held fixed. That envelope measures concentration of the result. It is not a confidence interval. At 81 the rule wins on 12 styles. At 100 it wins on 16, ties on Faro and loses on five. This is an exploratory budget comparison on one workbook.

## A panel card

Draw the first beer uniformly within the style. Use the [partner table](results/extension/pairing/partners_81.csv) to select the second. Read the matching numbered style column of the [card](results/extension/pairing/card_81.csv). A 2 requests that attribute for both, a 1 requests it on the first only and a 0 uses the unadjusted chemistry model. For example, in Low/No alcohol (13), beer 10 leads to beer 83. Rate bread aroma on beer 10 alone and 40 other attributes on both. Beer numbers use the **beer** column of the [source workbook](data/external/ATTRIBUTION.md).

| Individual ratings | Uniform pair, learned allocation | Learned pair, same allocation | Styles beating 100 uniform ratings |
|---:|---:|---:|---:|
| 25 | 0.845680 | 0.843598 | 7 |
| 50 | 0.840706 | 0.837141 | 11 |
| 75 | 0.836005 | 0.832010 | 11 |
| 77 | 0.835608 | 0.831635 | 11 |
| 81 | 0.834906 | 0.830804 | 12 |
| 90 | 0.833444 | 0.829129 | 15 |
| 100 | 0.831643 | 0.827238 | 16 |

The 81-rating card alone falls short with a uniform pair. It is the choice of partners that closes the gap. At equal style weight the learned rule first stays ahead from 75 onward. Ratings are reallocated separately at each budget. The realised curve need not be monotone.

## What an equal-chance design can change

Hold a style of $n$ beers out of training. Draw the first index $J$ uniformly. A matrix $P$ gives the conditional distribution of the second index $K$. Require zero diagonal and all row and column sums equal to one. Each beer then has probability $2/n$ of being tasted. Every untasted beer is equally likely to be scored. The expected error compares like populations, even when the two tastes are highly dependent.

For one attribute let $r_i$ be the standardised residual of the chemistry prediction. For two ratings add $\alpha(r_J+r_K)/2$ to every remaining forecast. For one rating add $\alpha r_J$ using its own one-rating coefficient. Let $R_k(P)$ be the expected average squared error over the $n-2$ other beers. Under a uniform off-diagonal plan $U$, the other beers furnishing the correction to any target form a uniform sample. The earlier finite-sample estimator therefore supplies the same coefficients and reference loss.

Expanding the squares, all terms involving only $J$ or only $K$ have fixed expectations. With two ratings the coefficient of $r_Jr_K$ is $2\alpha/(n-2)+\alpha^2/2$. With one it is $2\alpha/(n-2)$. Hence

$$
R_k(U)-R_k(P)=(\mathbb E_P-\mathbb E_U)\left[c_k(r_J-r_K)^2\right],\qquad
c_0=0,\quad c_1=\frac{\alpha_1}{n-2},\quad
c_2=\frac{\alpha_2}{n-2}+\frac{\alpha_2^2}{4}.
$$

Even fields rated on just one beer are affected because the second beer leaves the evaluation pool. This is a design for predicting the rest of the style after setting aside two samples. A task that also scores missing fields on those samples has a different loss.

Average the contrast over 50 attributes. A planner who knew all residuals would maximise this average over fair assignments. The optimum is a permutation without fixed points, found by linear assignment. To see why, the positive entries of a doubly stochastic matrix contain a perfect matching. Any set of rows sends mass equal to its size and each neighbouring column absorbs at most one. Subtract the minimum entry on the matching and repeat after rescaling. This decomposes the matrix into feasible permutations, one of which attains at least the average objective. At $n=3$ each unordered pair must have probability one third, leaving no room to improve.

## Learning the missing contrast

Residuals for a new style are unknown when the pair is chosen. Train a predictor of the contrast using only the other 21 styles. Their own residuals come from five inner folds split by whole style. Before fitting, remove every component of the form $u_j+u_k$ from both the input distances and the training contrasts, separately by style. Such components cannot affect the choice of a fair assignment. For a symmetric zero-diagonal matrix $D$, solve the off-diagonal least-squares projection using its row sums $s$,

$$
u_j=\frac{s_j-\sum_i s_i/[2(n-1)]}{n-2}.
$$

Each projected row now sums to zero. Ridge regression on the upper triangles uses pair weight $1/n$. Four feature sets give squared differences in standardised chemistry, pooled chemical ranks, predicted sensory values in training standard deviation units, and the concatenation of ranks and predictions. Ranks use the whole known chemical inventory, including the unlabelled style. Median imputation and scaling use the outer training data. Each penalty in 0.01, 0.1, 1, 10 and 1000 multiplies the average Gram diagonal. Project each predicted matrix, divide by its root mean square where nonzero and average the 20 scores equally. Use that full-panel assignment at every field budget.

| Pair objective at 100 ratings | Error | Styles ahead of uniform |
|---|---:|---:|
| Largest squared distance in standardised chemistry | 0.831929 | 13 |
| Largest absolute rank distance | 0.829109 | 13 |
| Largest weighted predicted sensory distance | 0.829276 | 12 |
| Uniform | 0.831643 | 0 |
| Fit without removing single-beer terms | 0.828599 | 16 |
| Projected fit | **0.827238** | 16 |
| Reverse the projected ordering | 0.835616 | 8 |
| Best assignment with all residuals known | 0.812831 | 21 |
| Worst assignment with all residuals known | 0.856347 | 0 |

The projected rule recovers about 23% of the available hindsight reduction. The result changes with the proxy. The [entire comparison](results/extension/pairing/summary.csv) includes all 40 single-model choices over squared and absolute differences and the combined ensemble (0.828104). These are development comparisons, with no independent replication cohort.

## How much choice can the panel retain?

Let each first beer have $d$ possible partners, sampled uniformly, and require every beer to appear in exactly $d$ such lists. Maximising the score is a capacitated bipartite assignment with degree $d$. The incidence constraints are integral. In the directed version, multiplying the rows on one side by minus one gives a network matrix. At one option there are 250 directed choices across all styles. At least half the available partners per beer, rounding up, yields 1,879 choices and error **0.828428**. That retains 73.0% of the improvement over all 3,620 directed choices. The [degree table](results/extension/pairing/partners.csv) includes every feasible degree within each style and its own hindsight bound. [Pooled budgets](results/extension/pairing/flexibility.csv) use the stated percentages of each style's available partners.

## Spending a fixed number of ratings

For each attribute and count $k$, the out-of-style training residuals give $a_k=\mathbb E[r_i\bar r_S]$ and $b_k=\mathbb E[\bar r_S^2]$ for uniform samples of $k$ other beers. Compute these by finite-population moments. Fit $\alpha_k$ by clipping $a_k/b_k$ to the unit interval. The estimated reduction is $2\alpha_k a_k-\alpha_k^2b_k$. For zero ratings use zero reduction. Sum over attributes by a dynamic program on attribute number and exact total cost. This optimises the uniform-pair training objective. The partner assignment uses the separate contrast criterion. The table isolates the effects of each step without claiming joint optimality for the unknown outcomes.

A [separate experiment](results/extension/pairing/ratings.csv) allows random ratings on up to 2, 3, 4, 5, 6, 8, 10 or 16 other beers per target. Sample a uniform ordering of the other beers and use the first $k$ for a field. With three available, 25 optimally allocated ratings score 0.845566 compared with 0.852846 for 25 distinct fields chosen uniformly. With 100 ratings the score is 0.829687. Raising the cap to 16 slightly worsens that result to 0.831759. The eligible version fits each count on all training styles that support it. The common version restricts all counts to styles supporting the effective cap. Each cap is reduced to the number of other beers when necessary. This experiment changes the sampling arrangement and cannot be added to the gains from choosing partners.

## Files and computation

- [Panel assignment](extension/e5_pairing.py) uses the [saved chemistry predictions](results/extension/pairing/predictions.npz) and [earlier coefficients](results/extension/e4_coefficients.csv). The prediction array indexes outer style, workbook row and attribute. Divide the stored integers by ten million. Each outer slice combines one held-out-style fit with five inner fits. The 132 fits use the earlier Extra Trees settings.
- [All 1,810 unordered pairs](results/extension/pairing/pairs.csv) use zero-based S1 data row positions. Forward and backward indicate the selected directions. [Style results](results/extension/pairing/styles.csv) include all proxy choices. The hindsight scores use labels solely for evaluation.
- [Rating allocation](extension/e6_ratings.py) exports [all style budgets](results/extension/pairing/joint_styles.csv). The string after the leading k gives the counts in S4 order from A_malt_all through overall. [Alternative caps by style](results/extension/pairing/ratings_styles.csv) and [attribute-level allocations](results/extension/pairing/ratings_allocations.csv) give the second experiment.
- Run with Python 3.13, NumPy 2.3.2, pandas 2.3.1, SciPy 1.15.3, scikit-learn 1.6.1 and openpyxl. The [Schreurs et al. workbook and attribution](data/external/ATTRIBUTION.md) accompany the project. Add the flag --refit to the first command to rebuild the chemistry predictions.

~~~bash
python extension/e5_pairing.py
python extension/e6_ratings.py
~~~
