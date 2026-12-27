# Choosing a rule with a limited trial budget

[Restocking](#restocking) · [Two messages](#two-messages) · [Credit score constraints](../fintechathon2026-credit-score-stability/thresholds.md)

![Worst average regret after small simulations and additional visits under equal message quotas](figures/policy_choice.png)

Panel A counts simulations of a single rule on one seed and one case. Panel B uses a 30% contact rate. Whiskers span five estimates from different sample partitions on the same people.

## Restocking

Which rule should a warehouse test first? Run all three static rules on three tasks under two common seeds. Stop if the same rule wins both rounds. Otherwise add a third seed and choose the best three-round mean. Across both environment pools and five duration mappings the rule spends **22.82 simulations per choice** on average. The highest mean regret across environments is **0.01016**, compared with 0.01043 for a fixed 27 simulations.

[Original scheduling problem](../shuwei2026-c-restocking/README.md) · [Static vs pilot](../shuwei2026-c-restocking/extension/e6_policy_pilot.py) · [Stopping rule](../shuwei2026-c-restocking/extension/e7_stop_on_agreement.py) · [All ten conditions](../shuwei2026-c-restocking/results/extension/e7_details.csv)

### How much can a fixed lottery guarantee?

Each environment has 300 matched random seeds, three cases per seed and five deployable rules. Average a rule's utility across the three cases before doing anything else. The clairvoyant policy is excluded. Let $U_{ej}$ be the mean in environment $e$ for rule $j$, and $D_{ej}=\max_k U_{ek}-U_{ej}$. The best lottery that must commit before observing pilot outcomes has value

$$
\min_{x\in\Delta_5}\max_e (Dx)_e=\max_{w\in\Delta_E}\min_j(w^TD)_j.
$$

A feasible mixture $x$ upper-bounds the minimum regret and feasible environment weights $w$ lower-bound it. The [linear program](../shuwei2026-c-restocking/extension/e6_policy_pilot.py) checks both values. This uses all empirical means and gives a hindsight benchmark over the specified pools. A separate mixture fitted to 60 emulated training pools has worst regret 0.05804 on the two nominal environments, illustrating the cost of changing the design population.

### Paying for information

For a uniform subset $S$ of $k$ seeds, select the rule with greatest pilot mean among a specified menu. Ties follow the order in the source. Evaluate that rule only on the remaining seeds. If $T_j$ is its sum over all 300 seeds, the remaining mean is $(T_j-\sum_{s\in S}U_{sj})/(300-k)$. Compare its expectation to the best fixed rule's full-pool mean, which is also that fixed rule's expected remaining mean. Take the maximum **after** averaging over pilot draws within each environment.

| Nominal durations, two environments | Simulations per decision | Worst mean regret |
|---|---:|---:|
| Best single rule by worst regret, RO-bma-static | 0 | 0.00756 |
| Best fixed lottery in hindsight | 0 | 0.00705 |
| FROZEN vs RO-feat-static, two seeds | 12 | 0.00668 |
| Four rollout rules, two seeds | 24 | 0.00650 |
| Four rollout rules, three seeds | 36 | 0.00571 |
| Add EDD-median to all four, three seeds | 45 | 0.00931 |

In the two-rule trial, FROZEN wins 22.09% of the draws in one environment and 87.79% in the other. That responsiveness is how a pilot can outperform even the best precommitted randomisation. More rules can also increase the chance of a noisy early win. [All menus](../shuwei2026-c-restocking/results/extension/e6_summary.csv) · [Selection frequencies](../shuwei2026-c-restocking/results/extension/e6_detail.csv)

### When to stop

Vary the duration mapping across all five archived pairs of $(\alpha,\beta)$. This creates ten conditions from two pools. The three static rules are FROZEN, RO-bma-static and RO-feat-static. Consider every one of the 44,850 initial pairs. For each pair with a common winner, evaluate that winner on the other 298 seeds. For disagreeing pairs, reveal a third seed and use the pooled winner of all three. Its score uses the other 297 seeds.

We can average the sequential decision exactly by visiting each of the 4,455,100 unordered triples just once. If $d(T)$ of a triple's three possible first pairs disagree, the triple's contribution is $d(T)$ times its remaining-seed mean divided by $3\binom{300}{3}$. Add the agreeing pairs' means divided by $\binom{300}{2}$. The identity $\sum_T d(T)=298N_{\text{disagree}}$ checks the stopping probabilities.

| Three static rules across ten conditions | Mean simulations | Average regret | Worst mean regret |
|---|---:|---:|---:|
| Fixed lottery over all five, hindsight | 0 | 0.01271 | 0.01964 |
| Two seeds | 18 | 0.00644 | 0.01365 |
| Three seeds | 27 | 0.00533 | 0.01043 |
| Stop on agreement | 22.82 | 0.00530 | 0.01016 |

The agreement rule saves 15.5% of simulations relative to always using three seeds. Its small numerical advantage in regret is descriptive. These are [exploratory menu comparisons](../shuwei2026-c-restocking/results/extension/e7_summary.csv) in a simulator. The repeated duration mappings share seeds. The rule needs access to a representative simulator before deployment, and the utility values do not deduct the trial cost.

### How much can we spend after the mix of winners changes?

![A hard cap on each deployment and a constraint on expected calls have different regret curves](figures/stopping.png)

The value of an extra simulation depends on **which** two winners have appeared. Write 0 for `FROZEN`, 1 for `RO-bma-static` and 2 for `RO-feat-static`. The first two winners give an unordered pair, with ties awarded to the lower index. There are 64 ways to continue or stop after each of 00, 01, 02, 11, 12 and 22. The plan `011010` continues on disagreement. The five direct choices require no simulations. The [plan table](../shuwei2026-c-restocking/results/extension/e8_plans.csv) gives each of these 69 choices a cost and a regret under each condition. Regret compares the best full-pool mean to the chosen rule on all seeds left after the pilot. No evaluation seed appears in its own pilot.

[The first calculation](../shuwei2026-c-restocking/extension/e8_stopping_budget.py) averages utility over every pair and triple, retaining each of the three possible initial pairs of a triple. Its [six contributions per condition](../shuwei2026-c-restocking/results/extension/e8_signals.csv) let us score any stopping plan without rerunning a simulator. For a lottery $x$ over plans and budget $B$ solve

$$
\min_{x\in\Delta_{69}} \max_e (Rx)_e
\quad\text{subject to}\quad Cx\le B\mathbf 1 .
$$

Here $R$ contains regrets in ten conditions. In the first design $C$ measures expected calls on those same conditions. Holding out the two pools at one duration mapping at a time yields a maximum of **25.0454** calls when the allowance is 24. Omitting a whole environment pool is a stronger change. The fitted lottery then uses no simulations and reaches a worst [omitted regret](../shuwei2026-c-restocking/results/extension/e8_transfer.csv) of 0.07127.

[The second design](../shuwei2026-c-restocking/extension/e9_population_budget.py) exploits the fact that only the counts of winners determine expected spending. For counts $n_0+n_1+n_2=300$ the pair probabilities are $n_i(n_i-1)/89700$ for a repeat and $2n_i n_j/89700$ for two different labels. A pilot with continuation bits $d$ therefore costs $18+9p^T d$ in expectation. Generate the 45,451 possible cost rows, begin with the pure compositions and a balanced one, then add the worst violating composition until all rows fit. The utility matrix still describes the ten observed conditions.

| Budget | Worst regret, ten cost rows | Maximum calls over all compositions for that fit | Worst regret, all cost rows | Worst regret, individual cap |
|---:|---:|---:|---:|---:|
| 0 | 0.019637 | 0.000 | 0.019637 | 0.019637 |
| 12 | 0.013924 | 12.000 | 0.013924 | 0.019637 |
| 18 | 0.011281 | 18.788 | 0.011407 | 0.012065 |
| 21 | 0.010333 | 22.316 | 0.010466 | 0.012065 |
| 24 | 0.009749 | 24.215 | 0.009776 | 0.012065 |
| 27 | 0.009495 | 27.000 | 0.009495 | 0.009495 |

The 24.215 and 25.0454 figures refer to different lotteries. The first uses all ten conditions at fitting time. The second comes from omitting one mapping before fitting. Under the population constraint the corresponding figures are 24.000 and 23.8283. [Budget comparison](../shuwei2026-c-restocking/results/extension/e9_scores.csv) · [Omitted mappings](../shuwei2026-c-restocking/results/extension/e9_transfer.csv) · [Individual caps](../shuwei2026-c-restocking/results/extension/e9_hard.csv).

**How to use a budget of 24.** With probability 0.021487 use `FROZEN` immediately. Otherwise run two rounds. Continue for any disagreement and with probability 0.380798 for 11. Stop on 00 and 22. In each pilot choose the rule with the largest mean over the rounds sampled. This plan can use 27 individual calls. With a hard ceiling of 24, take `FROZEN` immediately with probability 0.116327 and otherwise stop after two rounds. Only budgets 0, 18 and 27 can change the set of individually feasible plans. This statement is specific to the three-rule pilot family.

**Why the full curve is available.** For any probability vector $w$ over environments and nonnegative spending multipliers $v$, the function

$$
\ell(B)=\min_j (w^T R+v^T C)_j -B\sum_i v_i
$$

lower-bounds the optimum. Each feasible lottery gives an upper bound. Mixtures interpolate budgets linearly. At the intersection of two bounding lines, solve again. If the new upper bound touches the lines, the neighbouring intervals close by interpolation. Otherwise repeat on each side. The numerical tolerance is $10^{-9}$. The [frontier](../shuwei2026-c-restocking/results/extension/e9_frontier.csv), [primal lotteries](../shuwei2026-c-restocking/results/extension/e9_choices.csv) and [dual weights](../shuwei2026-c-restocking/results/extension/e9_dual.csv) record these calculations. The [policy calculator](../shuwei2026-c-restocking/extension/e10_trial.py) uses just the Python standard library and the stored lotteries. It marginalises the decision bits because only one pair is ever observed.

## Two messages

Who receives an email, and which one? With a fixed contact list and equal quotas, rank each recipient by the difference between the two response predictions. The common control prediction cancels. For both estimators at contact rates of 10%, 30% and 50%, retaining the uplift model’s list and matching messages gives higher estimated incremental response than letting that model make both decisions jointly. A joint allocation based directly on logistic response predictions does better still at 30% coverage.

[Campaign project](../meituan2026-coupon-uplift/README.md) · [Allocator and evaluation](../meituan2026-coupon-uplift/extension/e5_message_mix.py) · [All quotas and budgets](../meituan2026-coupon-uplift/results/extension/e5_summary.csv) · [Fold scores](../meituan2026-coupon-uplift/results/extension/e5_folds.csv)

### Exact allocation under two quotas

Let $a_i,b_i$ be predicted incremental visit probabilities relative to no message. We must assign message A to $m$ people and B to $n$ others, with $m+n\le N$. Sort by $a_i-b_i$ descending. If an earlier B and a later A are exchanged, the gain is the difference of their sorted keys and is nonnegative. Repeating exchanges yields an optimum with every A ahead of every B, allowing uncontacted people anywhere. Therefore the exact optimum is

$$
\max_{m\le j\le N-n}
\big\{\operatorname{TopSum}_m(a_1,\ldots,a_j)
+\operatorname{TopSum}_n(b_{j+1},\ldots,b_N)\big\}.
$$

Two heap passes supply all prefix and suffix sums. Sorting and reconstructing the best split give $O(N\log N)$ time and $O(N)$ space. No treatment-outcome data are needed at allocation time. With the same list fixed, select the top $m$ keys on the list. This depends only on $\hat\mu_A-\hat\mu_B$, so an error in a common baseline cannot change the message assigned within that list.

### Estimated visits per 1,000 eligible customers

The [Hillstrom experiment](https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html) randomly allocated 64,000 customers to men's apparel email A, women's apparel email B or no email. Use the two-week visit indicator. Each training fold fits separate outcome models per arm. Each held-out group of 12,800 people receives quotas computed from covariates and fitted models only. Five repeats use seeds 20261227–20261231 with five shuffled folds per repeat. The estimand covers **all eligible people**, including those left uncontacted.

For arm $a$ form $Z_{ia}=\hat\mu_{ia}+3\,1\{T_i=a\}(Y_i-\hat\mu_{ia})$ using the design probability of one third. Estimate the change per thousand by $1000\,N^{-1}\sum_{i,a\in\{A,B\}}\pi_{ia}(Z_{ia}-Z_{i0})$. Fractional plans give the exact expected value of randomising over the specified quotas. The tables also give unadjusted inverse-probability estimates and the in-model predictions.

| Contact 30%, equal message quotas | Logistic | Boosting |
|---|---:|---:|
| Random list and random message | 18.21 | 18.25 |
| Rank by mean response, random message | 22.22 | 21.99 |
| Rank by mean uplift, random message | 23.83 | 23.75 |
| Same uplift list, match the messages | 26.22 | **25.69** |
| Jointly optimise predicted uplift | 25.57 | 24.23 |
| Jointly optimise predicted response | **27.16** | 24.82 |

Joint uplift optimisation replaces 17.2% and 19.4% of the original uplift lists. It must weakly improve the predicted objective. For boosting it raises the model estimate from 32.45 to 33.27 relative to matching on the fixed list, but the held-out estimate falls from 25.69 to 24.23. Optimisation can exploit prediction error. The [five partitions](../meituan2026-coupon-uplift/results/extension/e5_repeats.csv) reuse the same trial. Their spread describes sensitivity to splitting, and cannot establish that small differences will persist in a new campaign. The outcome concerns email visits, with no observed coupon revenue in this experiment.

## Commands

From the portfolio root use NumPy, pandas and SciPy for the restocking calculations. The campaign also needs scikit-learn and the original CSV obtained through the project's [Hillstrom data instructions](../meituan2026-coupon-uplift/extension/e1_hillstrom_rct.py). Its SHA-256 digest is `0e5893329d8b93cefecc571777672028290ab69865718020c78c7284f291aece`.

```sh
python shuwei2026-c-restocking/extension/e6_policy_pilot.py
python shuwei2026-c-restocking/extension/e7_stop_on_agreement.py
python shuwei2026-c-restocking/extension/e8_stopping_budget.py
python shuwei2026-c-restocking/extension/e9_population_budget.py
python shuwei2026-c-restocking/extension/e10_trial.py 24
python shuwei2026-c-restocking/extension/e10_trial.py 24 --hard
python meituan2026-coupon-uplift/extension/e5_message_mix.py path/to/hillstrom.csv
```
