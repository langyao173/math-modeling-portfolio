# Which conclusions depend on the grouping of styles?

[Beer review](README.md) · [Inventory model](stock.md) · [All 240 policies](results/extension/stock/partition_scores.csv) · [Histograms](results/extension/stock/partition_counts.csv) · [Exact decisions and bounds](results/extension/stock/trade.json)

There are **1,362,350** ways to divide these 250 beers into five unordered batches of 50 without splitting any of the 22 styles. We evaluated all of them. With 25 additional requests per batch and ten reviews, the largest mean number of sensory flags comes from repeatedly requesting one assay, eugenol, on different beers. It averages 13.972 detections per 50 reviews. Updating the choice of both beer and assay after each result averages 13.041.

The choice of eugenol is the result of screening 47 assays on the same archive. A laboratory facing a genuinely new collection of styles has no guarantee of this ordering. The calculation removes variation from picking just a few partitions of this workbook. It does not remove variation from sampling a different population.

![Detection distributions and exact trade between the mean and worst expected number detected](../../reanalysis/figures/partition_games.png)

## A paired comparison on every partition

All policies begin with the same 23 routine fields and the same six-class descriptor model fitted on the other 200 beers. Each review is a place in the top ten of a batch. The primary event is a trained-panel mean of at least 1.5 on any of the five designated descriptors. Fifty-nine beers meet this definition. Each partition has exactly 50 review places. The assay budget below is **per batch**.

| Rule | Requests | Mean | 5th percentile | Median | 95th percentile | Full range |
|---|---:|---:|---:|---:|---:|---:|
| Routine only | 0 | 11.584 | 7 | 12 | 16 | 1–22 |
| Sequential choice | 25 | 13.041 | 9 | 13 | 17 | 2–25 |
| Five shared plates | 25 | 12.930 | 9 | 13 | 17 | 2–24 |
| Shared plates, local order | 25 | 12.604 | 9 | 13 | 16 | 2–22 |
| Shared plates, robust triple | 25 | 12.890 | 9 | 13 | 17 | 3–23 |
| Eugenol | 10 | 13.300 | 9 | 13 | 18 | 3–24 |
| Eugenol | 15 | 13.755 | 9 | 14 | 18 | 3–27 |
| Eugenol | 20 | 13.949 | 10 | 14 | 18 | 3–25 |
| Eugenol | 25 | **13.972** | 10 | 14 | 18 | 4–24 |

Fixed-assay policies choose five still-untested beers at a time using current one-step gains. The returns from a plate update the review cutoff before the next five are chosen. Each beer receives at most one extra test under a fixed assay. The unrestricted rules permit three distinct tests and use the same gain calculation. A nonreturn still counts. Local and robust triples are [chosen on the training set](stock.md#does-the-order-help-in-the-review-queue). No cross-fit inventory is used to dispatch these requests.

Eugenol at 25 beats the sequential policy on 805,939 partitions, ties it on 254,059 and loses on 302,352. Its last five requests add only 0.024 detections to the mean. The [earlier three style partitions](README.md) gave the sequential policy 16.67. Only 8.60% of all partitions give it 17 or more. These overlapping splits reuse the same observations and do not supply independent replications.

## Counting without resampling

1. Enumerate all subsets of styles containing exactly 50 beers. There are 2,805. Exactly two cannot be completed to a partition. The [batch list](results/extension/stock/style_batches.csv) gives both of them ID −1 and weight zero.
2. Among the remaining styles, pick a pivot with the fewest candidate batches in the original list, breaking ties by style index. Branch over every feasible batch containing it. Remove those styles and repeat. Every partition contains one and only one such batch at each step. This counts an unordered partition once.
3. Fit each extendible batch once. Its complement is fixed, so the same policy gives the same decisions regardless of how that complement is divided. The [2,803 by 240 count table](results/extension/stock/holdout_hits.csv.gz) holds routine, sequential, three shared-plate policies and 47 fixed assays at five budgets. Add five counts for a partition. Each batch occurs in 33 to 87,264 partitions. Averaging batches equally would answer a different question.

An inventory guarantee can change too. Re-evaluating the binary information model on all 2,803 training sets, the unrestricted three-step order attains every prefix maximum on 2,254 sets. Its smallest retained fraction is 91.93%. The three-type stock selected on the original fits falls from 74.34% to 53.04% in the least favourable new fit. The original nine-type stock reaches at least 70.06%. These [additional scenarios](results/extension/stock/holdout_information.csv) leave the earlier finite optimum intact but show why the set of possible fits belongs in a procurement specification.

## One assay before the grouping is known

Now suppose the laboratory chooses a probability vector $x$ over 47 assay types before learning the grouping. The grouping may depend on that vector but must be fixed before the random draw. Draw **one** type for the entire partition. Use it for 25 requests in each batch. Write $A_{sj}$ for total hits under partition $s$ and assay $j$, and $m_j$ for the uniform partition mean.

The objective is to maximise $m^\top x$ subject to $Ax\ge g\mathbf1$ and $x$ in the simplex. The floor $g$ applies to expected hits over the laboratory's draw for each partition. It makes no promise about an individual draw. Randomisation trades average detections for protection against grouping.

| Required floor | Largest mean | One attaining draw, in field-number order |
|---|---:|---|
| 4 | 13.972434 | Eugenol alone |
| 14/3 | 13.828281 | 138 and 145 in proportions 2, 1 |
| 93/19 | 13.650344 | 20, 53, 138, 145 in proportions 3, 1, 8, 7 |
| 5 | 13.523840 | 20, 38, 53, 108, 138, 145 in proportions 12, 9, 8, 11, 49, 37 |
| 717/143 | 13.487623 | 17, 20, 38, 53, 108, 138, 145 in proportions 7, 30, 25, 9, 29, 110, 76 |

**Six possible assays are necessary to reach five. Seven are necessary to attain the maximum of $717/143$**, about 5.014. Neither the highest mean nor the greatest protection makes every partition better than routine screening. In a separate game that maximises worst gain over routine, the optimal value is still negative, $-38132/15349$, when exactly 25 requests must be made. Permitting the laboratory to decline all tests would secure zero.

### A short proof using seven partitions

The [game file](results/extension/stock/games.json) supplies a lottery over seven adverse partitions. Under those weights, every assay except the seven in the final row scores strictly below $717/143$. The seven remaining columns and the seven supporting partitions give an integer matrix of determinant 15,774. The exhibited seven-assay draw attains at least $717/143$ on every partition. Equality forces every supporting partition to tie at that value and all other assay weights to vanish. The nonsingular matrix then determines the lottery uniquely.

To prove the six-assay minimum, call that same set of seven rows $B$, now retaining all 47 columns. For each of fields 20, 38, 53, 108, 138 and 145 the [certificate](results/extension/stock/trade.json) gives nonnegative weights $u$ and an intercept $b$ with $B^\top u+b\mathbf1\le e_j$. Hence $x_j\ge 5\sum_i u_i+b$ for any policy guaranteeing five. The six lower bounds are $1/16$, $4/89$, $3/358$, $11/203$, $37/114$ and $40/171$. All are positive. The six-field policy above attains the floor, closing the bound.

The exact frontier has seven vertices and six segments. For each segment the code produces a price $\lambda$ and a nonnegative vector of partition weights $w$ summing to $\lambda$. The inequality $m+A^\top w\le c\mathbf1$ gives $m^\top x\le c-\lambda g$. Both endpoints attain this bound. Mixtures attain every intermediate value. The optimiser locates the active inequalities, then rational arithmetic checks both sides on the saved integer outcomes. The underlying fitted model and measurement quadrature use floating point.

## Running the calculations

From this folder, with the [public inputs and dependencies](stock.md#does-the-order-help-in-the-review-queue) and SymPy installed, run the following. The last two commands use the saved hit counts and need no model refits.

~~~bash
python extension/style_partitions.py --fit --jobs 4
python extension/style_game.py
python extension/style_frontier.py
~~~

[Batch and partition enumeration](extension/style_partitions.py) · [Exact games at five budgets](extension/style_game.py) · [Full mean versus minimum frontier](extension/style_frontier.py) · [Field names](results/extension/stock/fields.csv)
