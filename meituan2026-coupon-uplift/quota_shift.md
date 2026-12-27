# How much can the message mix change before waiting loses its advantage?

Suppose a retailer can reach either 30% or 50% of its customers. Does the larger campaign benefit more from waiting until the quantities of two messages are known?

I studied this question using a randomized email experiment on 64,000 customers. Under a boosted model, **the estimated value of waiting increases at every common message mix**. It can fall if the two campaigns face different distributions of that mix, even when both average 50% of message A. The smallest average change that erases the increase is **9.22 percentage points** of the planned A share.

This is an exploratory sensitivity analysis of the [Hillstrom estimates](commitment.md). The result depends on the learner, the comparison list and how the sample is split. It concerns the change in the value of waiting between two contact rates.

[Two-page research note and code sample](paper/quota_shift.pdf) · [Python calculation](extension/e8_quota_shift.py) · [Estimates and bounds](results/extension/e8_bounds.csv) · [Distributions at the threshold](results/extension/e8_witness.csv) · [Figure](figures/extension/quota_shift.pdf)

## A decision before the quotas arrive

The retailer can wait to choose both recipients and messages, or choose recipients early and assign the messages later. In the second policy I protect the list against the worst loss in predicted visits over every possible quota. This may require a lottery for the final name. Each policy contacts the same number of people at a given rate.

For a planned fraction $q$ of message A, let $g_r(q)$ be the estimated additional visits per 1,000 eligible customers from waiting, at contact rate $r$. Positive values favor waiting. The earlier analysis averaged over all integer quotas and found $-0.897$ at 30% contact and $+1.302$ at 50%. I now let the planned share vary. If $Kq$ lies between integers, choose the neighboring quotas with probabilities that preserve its expectation. This makes $g_r$ linear between adjacent quota fractions.

![Difference in the value of waiting across reach levels and the four pairs of shares that attain the transport threshold](figures/extension/quota_shift.png)

*Panel A shows the difference between the two gains at each common share of A. The dashed line touches the curve at two shares. Panel B pairs the two campaigns at the smallest average change that brings the difference to zero. The percentages above the dots are probabilities of the four pairs.*

## What survives a common distribution?

The smallest pointwise difference $g_{50}(q)-g_{30}(q)$ is 0.5404 visits per 1,000. If both campaigns draw from the same distribution with mean one half, a supporting line gives a stronger lower bound. In the units of the figure, its equation to six decimal places is

$$
\ell(q) = 1.762610 - 1.859526 q .
$$

The line lies below the difference at every knot, up to rounding. Between knots both sides are linear. Taking expectations gives a lower bound of **0.83285**. A mixture with probability 0.54170 on a share of 36.693% and the rest on 65.729% attains the bound to the precision shown.

Allow each campaign its own distribution with the same mean, and the lower bound falls to **−0.96163**. The sharp question is how different these distributions must be to reach zero.

## Pricing a change in the mix

Let $X$ and $Y$ be the planned shares of A at 30% and 50% reach. Couple them to minimize a cost subject to

$$
E[X]=E[Y]=1/2, \qquad E[g_{50}(Y)-g_{30}(X)]\le 0.
$$

With cost $|X-Y|$, the minimum is the smallest first Wasserstein distance between two distributions that can erase the increase. With cost $\mathbf{1}\{X\ne Y\}$ it is the smallest total variation distance. Both are distances between distributions of the planned shares. Neither counts how many customers change.

| Probability | A share at 30% reach | A share at 50% reach |
|---:|---:|---:|
| 25.39% | 11.484% | 27.469% |
| 15.39% | 23.880% | 27.469% |
| 39.56% | 65.781% | 65.516% |
| 19.66% | 88.438% | 65.516% |

This coupling makes the two estimated gains equal at −0.604 visits per thousand. Averaging the absolute changes gives 9.221 percentage points. A different coupling gives the total variation threshold of 0.41294.

### Why the calculation is sharp

A held-out fold contains 12,800 people. The two campaign sizes are 3,840 and 6,400. The union of their quota fractions contains 8,961 knots. Round both planned shares onto these knots with the same uniform draw, using the adjacent knots and preserving each conditional mean. The rounding preserves both expected gains. It is monotone, so it preserves expected absolute distance for each pair. Equal inputs stay equal, so disagreement probability cannot increase. This reduces both continuous problems to finite linear programs.

For costs $c(x,y)$, a lower bound follows from any four numbers $u,v,w,z$ with $z\le 0$ satisfying

$$
u+v x+w y+z\,[g_{50}(y)-g_{30}(x)]\le c(x,y)
$$

for every pair of knots. Under the mean and sign constraints, expected cost is at least $u+(v+w)/2$. The four pairs above attain this value for absolute distance. The CSV supplies the coefficients for both costs.

There are 80,299,521 possible pairs. The [algorithm](extension/e8_quota_shift.py) solves a small linear program on candidate pairs and adds the most violated inequality until none exceeds the tolerance of $10^{-8}$. For absolute distance, separate $x\le y$ from $x\ge y$. In the first region, maximizing the violation for a given $y$ requires only the running maximum of $(v+1)x-zg_{30}(x)$ over $x\le y$. The other region reverses the roles. For disagreement, compare the best diagonal pair with the separate maxima less one. Each search takes linear time in the number of knots.

## How the result changes with the model

| Estimator and early list | Minimum with common mix | Minimum with separate mixes | Smallest average shift in percentage points |
|---|---:|---:|---:|
| Boosting, doubly robust, protected | 0.833 | −0.962 | 9.22 |
| Boosting, inverse probability weighting, protected | 0.751 | −0.732 | 11.07 |
| Boosting, doubly robust, equal weights | −0.172 | −1.927 | 0 |
| Logistic regression, doubly robust, protected | −1.418 | −1.742 | 0 |

The equal-weight list ranks customers by the sum of both fitted effects. A zero threshold means the comparison can already reverse under a common distribution. The first two numerical columns report changes in **estimated** visits per 1,000. The mean constraint applies to every row.

The primary analysis averages the gain curves over five partitions, each with five folds, before solving for the worst case. Optimizing on each partition separately gives common-distribution minima of 1.361, −1.001, 0.287, 0.103 and −0.600. Two partitions therefore admit a reversal without any distribution change. All partitions reuse the same trial. The bounds characterize the estimated curves and do not measure sampling uncertainty. The email trial measures visits, with no observation of coupon profit or the cost of waiting.

## Code and data

From the project folder, run the first command on the [aggregate curves](results/extension/e8_curves.npz). The second draws the figure. The third regenerates the curves and estimates from the [original Hillstrom data](extension/e1_hillstrom_rct.py).

~~~sh
python extension/e8_quota_shift.py
python extension/e8_figure.py
python extension/e8_quota_shift.py path/to/hillstrom.csv
~~~

To build the [two-page note](paper/quota_shift.tex), run `pdflatex -halt-on-error quota_shift.tex` twice in `paper/`. The note includes the search function directly from the Python source.

The analysis used Python 3.13.5, NumPy 2.3.2, pandas 2.3.1, SciPy 1.15.3 and scikit-learn 1.6.1 with one numerical thread. [Model fitting](extension/e5_message_mix.py) uses five shuffled five-fold partitions with seeds 20261227 through 20261231. [List construction and outcome estimation](extension/e6_list.py) use the same assignments as the earlier experiment. The doubly robust estimate corrects each fitted arm outcome by three times its observed residual when assigned to that arm. The inverse probability estimate uses the weighted outcome alone.

The archive holds one array per learner and reach. Its axes are partition, early list (protected, equal weights), estimator (fitted, inverse probability, doubly robust) and integer quota of A. Each entry averages the five folds. The [full table](results/extension/e8_bounds.csv) reports all 72 combinations of learner, comparator, estimator and partition summary. Empty distance fields mean the lower bound stays positive even with separate distributions. The [paired shares](results/extension/e8_witness.csv) use integer ticks in units of 1/19,200.
