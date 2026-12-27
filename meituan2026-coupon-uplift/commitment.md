# Locking a contact list before the message mix is known

A retailer must contact $K$ people. Tomorrow it learns how many copies $k$ of message A it has, with the remaining $K-k$ assigned to B. It can verify a larger pool today and choose the final list tomorrow, or lock exactly $K$ names today. How many extra names remove all predicted regret? How well can a locked list do?

In the Hillstrom email experiment, at a contact rate of 30% the first option needs about **5,927 candidates under logistic regression and 6,031 under boosting** for 3,840 contacts. For the second option we can lock 3,839 names and randomise the last place between two people. This attains the smallest worst expected loss in the fitted scores for every such fold. The gain from waiting looks different in actual visit estimates.

![Quota-specific predicted losses and held-out estimates of waiting](../reanalysis/figures/mailing.png)

*A. Boosting at 30% contact. Both lists assign messages after the mix is known. B. Free selection minus the protected list, averaged uniformly over every integer quota. Bars span five estimates from different splits of the same trial. Positive values favour waiting.*

## Two lists that cover every quota

Write $a_i,b_i$ for predicted incremental visits relative to no email. Let $V(k)$ be the highest total when both the recipients and messages can wait. For a locked list $L$, $V_L(k)$ is the sum of its $b_i$ plus its $k$ largest differences $d_i=a_i-b_i$.

Take a top-$K$ list for A and one for B. Their **union is sufficient** to achieve $V(k)$ for every $k$. If a solution uses an outsider for A, at least one of the $K$ preferred A recipients is uncontacted, so substitute that person. Apply the same argument to B until no outsiders remain. A pool that works for every quota must also support both extremes. Its minimum size is therefore the smallest possible union, including ties.

To minimise that union, first include everyone strictly above each cutoff. Fill tie slots with people already required by the opposite arm, then use shared ties together before filling any remaining positions. These steps maximise the intersection because a match with a required name consumes one tie slot while a match between two optional names consumes two.

| Learner | Contact rate | Contacts | Minimum pool, mean | Range across folds | Mean recipient exchanges |
|---|---:|---:|---:|---:|---:|
| Logit | 10% | 1,280 | 2,147.36 | 1,777–2,505 | 948.08 |
| Logit | 30% | 3,840 | 5,926.52 | 5,261–6,733 | 2,598.76 |
| Logit | 50% | 6,400 | 9,008.76 | 7,713–10,332 | 3,314.76 |
| Boosting | 10% | 1,280 | 2,092.60 | 1,988–2,237 | 900.44 |
| Boosting | 30% | 3,840 | 6,030.88 | 5,802–6,313 | 2,576.24 |
| Boosting | 50% | 6,400 | 9,110.36 | 8,749–9,404 | 3,642.72 |

The last column counts recipient substitutions as $k$ rises one unit at a time along one optimal path, starting from all B. It can exceed the number of extra candidates because someone can leave and return for the other message.

**Computing every quota in one sweep.** Regard no contact as a third assignment. From an optimum, change the required counts by one unit from B to A. The difference to any new optimum decomposes into a B-to-A path and cycles between assignment types. No cycle has positive gain because the old allocation is optimal for its counts. A simple path either switches one B to A or releases a B and moves an uncontacted person to A. Choose the more valuable of

$$
\max_{i\in B}d_i,\qquad \max_{j\in U}a_j-\min_{i\in B}b_i,
$$

where $U$ is the uncontacted group. Heaps for these three extrema give all $K+1$ values and the held-out scores of one optimal path in $O((N+K)\log N)$ time. Ties favour a direct switch and then the earlier source row. The first B list uses stable score order.

## What if exactly K names have to be locked?

Let a lottery over lists minimise

$$
R^*=\min_{\mathcal L}\max_{k\in Q}\{V(k)-\mathbb E_{L\sim\mathcal L}V_L(k)\}.
$$

The quota can respond to the lottery law. The draw is private until the quota has been chosen. The realised list always has $K$ distinct names and each quota is met exactly. This is an optimisation of predicted visits. All decisions use features and training-fold estimates alone.

### Full range of quotas

The endpoints alone give a lower bound. Put weight $w$ on the all-A quota and $1-w$ on all B. Every lottery has worst loss at least

$$
wV(K)+(1-w)V(0)-\operatorname{TopSum}_K\{w a_i+(1-w)b_i\}.
$$

The finite search in [E6](extension/e6_list.py) intersects the weighted value lines of two lists whose slopes straddle $V(K)-V(0)$. A strictly better line at the intersection replaces one of the bounding lines. At equality both lists maximise weighted value. Every differing name is tied at the cutoff. Exchange those names one at a time until one exchange brackets the target slope. Mixing the two adjacent lists equalises endpoint regret and attains the lower bound there. A single list suffices if it already has the target slope.

A separate calculation checks every interior quota against that same lower bound. In **all 150 instances**, equality holds with one random exchange. The evidence covers **576,150** integer quota values across instances. All optimisations in E6 use predicted uplifts rounded to the nearest millionth, integer heap keys and rational weights. A six-decimal score changes any plan's predicted value by at most $K/(2\cdot10^6)$ in either direction relative to unrounded scores for the same assignments. The worst observed cost of fixing the better of the two adjacent lists was 0.03521 predicted visits per fold of 12,800 people, about 0.00275 per thousand.

| Learner | Contact rate | Equal-weight list | Protected list | Mean weight on all A |
|---|---:|---:|---:|---:|
| Logit | 10% | 0.975 | 0.658 | 0.349 |
| Logit | 30% | 1.008 | 0.865 | 0.551 |
| Logit | 50% | 2.046 | 1.496 | 0.737 |
| Boosting | 10% | 0.944 | 0.787 | 0.445 |
| Boosting | 30% | 2.391 | 1.885 | 0.576 |
| Boosting | 50% | 3.372 | 2.430 | 0.604 |

*Mean of fold-level worst predicted regrets per 1,000 eligible people. The equal-weight list ranks by $a_i+b_i$ and then matches the messages to the quota. The last column is a dual weight on quota scenarios. It does not estimate the campaign's actual share of A.*

### Why the interior can matter

Consider $K=2$ and four pairs of scores $(0,0),(0,0),(1,-2),(-2,1)$ in tenths of a visit. The best response after the quota is revealed has values $(1,2,1)$ in these units. Choosing both neutral names gives endpoint regret one and interior regret two. It is uniquely best for the endpoint problem.

The full game has value $4/3$. Choose the two neutral names with probability $1/3$, and with probability $1/3$ each take one neutral and one of the two specialists. The three expected regrets all equal $4/3$. Uniform weights on the three quotas give a matching lower bound because the mean payoff of any fixed list is at most zero. This example also shows why a general solver should consider **every allowed quota**.

## A general game for any quota interval

Let $x_i$ be the probability of including person $i$, with $0\le x_i\le1$ and $\sum x_i=K$. Sort by decreasing $d_i$. For each prefix let $X_j=\sum_{i\le j}x_i$. Draw one uniform offset $U$ in $[0,1)$ and include $i$ if $[X_{i-1},X_i)$ contains an integer plus $U$. Every prefix count $C_j$ is either $\lfloor X_j\rfloor$ or $\lceil X_j\rceil$, with expectation $X_j$.

For a realised list,

$$
V_L(k)=\sum_{i\in L} b_i + k d_N +
\sum_{j<N}(d_j-d_{j+1})\min(k,C_j).
$$

Since $k$ is integer, the construction attains $\mathbb E\min(k,C_j)=\min(k,X_j)$ for **all** $j,k$. Concavity makes this an upper bound for every lottery with the same inclusion probabilities. Thus one systematic draw implements the fractional optimum simultaneously at all quotas.

For a price $p$, put $h_i(p)=\max(a_i-p,b_i)$ and $F_Q(p)=\max_{k\in Q}\{V(k)-kp\}$. The best fractional assignment at quota $k$ is $\min_p \{kp+x^\top h(p)\}$, by filling the highest differences first. Maximising regret over the quota and price gives the linear program

$$
\min_{x,R} R,\qquad R\ge F_Q(p)-x^\top h(p)
\quad (p\in\{d_1,\ldots,d_N\}).
$$

The bounds and total on $x$ still apply. A threshold at a difference always attains the inner minimum, including the two extreme quotas. [E7](extension/e7_bands.py) adds violated prices using cumulative sums, starting with extreme and boundary prices. A distribution $\lambda$ over the prices gives a lower bound

$$
\sum_p\lambda_p F_Q(p)-
\operatorname{TopSum}_K\left\{\sum_p\lambda_p h_i(p)\right\}.
$$

We compare that bound with the actual weighted lists on every admissible integer quota. The real-valued linear solver uses tolerance $10^{-9}$ and the offset breakpoints use billionths. The largest observed gap between the lower bound and the realised upper bound is below $10^{-6}$ predicted visits per fold.

### When the quota setter can see the draw

Visibility changes the order of expectation and maximisation. Its extra expected cost under systematic sampling is at most

$$
\sum_{j<N}(d_j-d_{j+1})f_j(1-f_j)
\ \le\ \frac{\max_i d_i-\min_i d_i}{4},
\qquad f_j=X_j-\lfloor X_j\rfloor .
$$

Indeed, relative to the fractional payoff, the random sum of B scores contributes a centred term independent of $k$. For each prefix the loss in the truncated count is bounded above by $(X_j-C_j)_+$ simultaneously for all quotas. Its expectation is $f_j(1-f_j)$. Taking a maximum before averaging therefore adds at most the displayed bound. At least one deterministic list in the support meets the same guarantee.

The constant is sharp. With $K=1$ and the two score pairs $(1,0),(0,1)$, a fair draw loses $1/2$ in expectation against either fixed quota. A visible list lets the quota setter force loss one. The span of the two differences is two.

## What is advance knowledge of a quota interval worth?

Fix 3,840 contacts. Use the same narrower interval twice. First keep the list optimised for all possible quotas, then optimise for the announced interval. The difference isolates the value of **changing the list**, with the same worst-case quotas on both sides.

| Learner | Share of A | Original list | Revised list | Equal weights | Mean held-out visits, original → revised |
|---|---:|---:|---:|---:|---:|
| Logit | 25–75% | 0.548 | 0.371 | 0.539 | 25.91 → 25.97 |
| Logit | 40–60% | 0.426 | 0.113 | 0.396 | 26.03 → 25.36 |
| Boosting | 25–75% | 1.149 | 0.755 | 1.477 | 25.44 → 24.23 |
| Boosting | 40–60% | 0.865 | 0.185 | 1.044 | 25.48 → 24.10 |

*The three middle columns report mean worst predicted regret per 1,000. The final column estimates additional visits per 1,000 over no email, averaging uniformly over the permitted integer quotas. These criteria need not rank lists alike.*

The revised lists reduce fitted worst regret on every one of the 100 instances, covering another 134,500 quota values. The offset rule uses two lists on 80 instances, three on 18 and four on two. The largest extra cost from revealing the draw in the implemented lotteries is 0.0164 predicted visits per fold. The interval experiments were motivated by the full-range results and reuse the same data.

## Estimating the value of waiting

Use the [Hillstrom experiment and the same train-test assignments as E5](../reanalysis/pilots.md#estimated-visits-per-1000-eligible-customers). The outcome is a visit in two weeks. Within five shuffled five-fold partitions of 64,000 people, fit separate models for men's email A, women's email B and no contact. Each evaluation fold has 12,800 eligible people. The five seeds are 20261227 through 20261231. Scores and list membership use no held-out treatments or outcomes. For each arm $j$, compute

$$
Z_{ij}=\hat\mu_{ij}+3\,1\{T_i=j\}(Y_i-\hat\mu_{ij}).
$$

Sum the assigned contrasts $Z_{ij}-Z_{i0}$, averaging over the list lottery where applicable, and divide by the entire eligible population in thousands. The factor three uses the original equal arm probabilities. The outcome correction uses the unrounded model estimates. An inverse probability estimate without outcome adjustment is also reported. For a single descriptive summary, weight every integer quota equally. This weighting is a design choice, independent of the original experiment.

| Learner | Contact rate | Equal weights | Protected | Free to wait | Predicted gain from waiting | Estimated gain |
|---|---:|---:|---:|---:|---:|---:|
| Logit | 10% | 10.79 | 10.64 | 9.81 | 0.32 | −0.84 |
| Logit | 30% | 25.40 | 25.31 | 24.87 | 0.49 | −0.44 |
| Logit | 50% | 41.36 | 40.47 | 39.91 | 0.86 | −0.56 |
| Boosting | 10% | 9.80 | 9.68 | 9.25 | 0.44 | −0.43 |
| Boosting | 30% | 25.01 | 24.86 | 23.97 | 1.14 | −0.90 |
| Boosting | 50% | 38.96 | 37.60 | 38.90 | 1.36 | 1.30 |

Values are additional visits per 1,000 eligible people. Gains compare free selection with the protected list and use unrounded means. At 30% contact with boosting the estimated gain is negative in each of five partitions. At 50% contact it is positive in each. The free rule improves the fitted objective at every quota by construction. A fitted score can misorder people on the margin, and the free rule can act on more of those comparisons. The equal-weight list has the highest visit estimate in all six uniform-quota summaries. This remains one email trial, with repeated use of the same people. The five partitions do not give five independent experiments, and the trial measures neither coupon profit nor the cost of keeping candidates available.

## If the two campaigns face different quotas

[How much can the message mix change?](quota_shift.md) considers all planned mixes at 30% and 50% reach. It gives a sharp lower bound when both campaigns face the same distribution, then constructs two distributions that erase the increase in the estimated value of waiting.

## Code and tables

Use the [project data instructions](extension/e1_hillstrom_rct.py) for the source CSV. The shared [model fits](extension/e5_message_mix.py) check the original file digest. The analysis requires NumPy, pandas, SciPy and scikit-learn. From this directory run

```sh
python extension/e6_list.py path/to/hillstrom.csv
python extension/e7_bands.py path/to/hillstrom.csv
```

- [Exact full-range results](results/extension/e6_designs.csv) include rational endpoint weights and worst losses in millionths of an expected visit across the whole fold, the minimum pool size and the extra loss of fixing the better adjacent list.
- [Fold estimates](results/extension/e6_folds.csv) and [summary](results/extension/e6_summary.csv) use `pct_A=-1` for the uniform mean across **all** integer quotas. Other rows give selected quotas five percentage points apart. `single` fixes the better adjacent list, `equal` ranks by the unweighted sum of uplifts and `free` can wait until the quota is known.
- [Narrower ranges](results/extension/e7_bands.csv) give the lower bound, implemented upper bound, expected worst regret after observation, best supported single-list regret and the prefix bound in expected visits per fold. Policy columns use visits per 1,000 eligible people. `outer` retains the original full-range list, while `protected` uses the announced interval.
