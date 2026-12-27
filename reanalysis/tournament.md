# How fast can a forecaster learn between match days?

[Next study](early_result.md) · When does it matter which result arrives first?

At the end of the 2022 World Cup the model including Elo retained just 0.70% of the weight. It then had lower loss in 2026. We separate two decisions. Should a new tournament reset the weights? How fast can they move between match days?

Before kickoff we limit the daily update using every possible set of outcomes. Six matches on 27 June 2026 allow 729 win, draw and loss combinations. The largest share of the fast forecast consistent with the cumulative loss bound is about **60.16%** that day. In an offline study of 82 match days the full fast forecast is admissible on 63.

[Daily forecast code](tournament.py) · [New decision rule](guarded_forecast.py) · [Losses](results/guarded_scores.csv) · [All daily choices](results/guarded_paths.csv) · [Match predictions](results/guarded_predictions.csv)

![Tournament restarts and the loss of carrying one tournament's beliefs into the next](figures/tournament.png)

The left panel shows the ordinary likelihood update with two experts before adding the constraint. Dates with several matches use a single vector of weights. The right panel subtracts the loss of their equal mixture. A negative value means an improvement.

## A bound at the end of every match day

Consider $K$ experts that issue strictly positive probability triples before a batch of at most $M$ matches. All matches in that batch are forecast before any result enters the update. Here $M=6$. Let $L_j$ and $L$ be the cumulative log losses of expert $j$ and of the published mixture since the last reset. Define

$$
\Phi(L_1,\ldots,L_K)=-M\log\left(\frac{1}{K}\sum_{j=1}^K e^{-L_j/M}\right).
$$

**Claim.** We can follow a proposed set of forecasts as closely as possible along a line segment while maintaining $L\le\Phi$ at every batch end. Hence $L-\min_j L_j\le M\log K$, regardless of the sequence of outcomes.

**A feasible starting point.** Take $w_j\propto e^{-L_j/M}$ and $s_i=\sum_j w_j p_{ij}$ for match $i$. For any outcome vector $y$ of length $m\le M$, the weighted geometric mean inequality gives

$$
\sum_j w_j\prod_{i=1}^m
  \left(\frac{p_{ij}(y_i)}{s_i(y_i)}\right)^{1/M}
\le \sum_j w_j\frac{M-m+\sum_i p_{ij}(y_i)/s_i(y_i)}{M}=1 .
$$

Take logs and multiply by $M$. The loss of $s$ on this batch is at most the increase in $\Phi$. Since both cumulative losses start at zero, induction gives a feasible forecast on any history. The upper bound on regret follows by retaining the term of the best expert in the sum for $\Phi$.

**Using the slack.** Let $f_i$ be the mixture with faster weights $\propto e^{-L_j}$, and let $q_i(\gamma)=(1-\gamma)s_i+\gamma f_i$. For each possible vector of results, compute the updated expert losses $L'_j(y)$. Choose the largest $\gamma\in[0,1]$ such that

$$
L-\sum_i\log q_i(\gamma)(y_i)\le \Phi(L'_1(y),\ldots,L'_K(y))
\quad\text{for every } y.
$$

Each left side is convex in $\gamma$. Its feasible set contains zero, so the intersection is an interval containing zero. One bisection finds its right endpoint. The fast forecasts could come from any model available before the batch. Enumeration is practical here because each batch has at most $3^6=729$ outcomes. Across these 82 dates the procedure inspects 5,730 possible result vectors for each configuration. It never enumerates full tournament histories.

![Largest feasible share of the fast model and the binding outcome constraint](figures/guarded.png)

The second panel asks how much slack would remain under the least favourable result vector for each of the two choices, given the same history up to that date. The black curve respects the bound by construction. A negative grey value would remove that guarantee. The two-expert bound is $6\log 2=4.159$ **total** log-loss units per tournament, with a largest observed end-of-date regret of 0.704. Resetting three times gives three separate guarantees.

## What the choice changes

The [first two models](../apmcm2026-llm-a-worldcup/results/extension/e2_match_level_predictions.csv) refit the contest features alone and jointly with Elo. Their 50:50 average here is specific to this pair. All six archived forecasters enter the larger comparison. The target is the archived three-way score outcome. These are historical calculations with stable date ordering, no evidence of live forecasts or of when each input was posted.

| Experts and history | Fixed uniform | Rate 1/6 | Full rate | Largest feasible share |
|---|---:|---:|---:|---:|
| Two, restart each cup | 0.92975 | 0.92607 | 0.92093 | **0.92037** |
| Two, carry history | 0.92975 | 0.93240 | 0.93914 | 0.93876 |
| Six, restart each cup | 0.93198 | **0.92917** | 0.93180 | 0.93028 |
| Six, carry history | **0.93198** | 0.93217 | 0.94255 | 0.94203 |

The entries are mean log losses across 232 matches in 2018, 2022 and 2026. With two experts, changing the restart decision moves the result much more than adding the daily constraint. With six experts, the slower fixed update wins after restarts. The loss difference of 0.00056 between two fast variants on three tournaments is too small to establish a general ranking. The pathwise bound follows from the argument above and does not depend on this ranking.

**Why equal mixing is a strong fixed baseline.** For two experts, each tournament's loss $\ell_t(w)$ is convex in the Elo-model weight $w$. The individual minima are at 0.4944, 0 and 1. Subtract each tournament's own minimum and minimise the largest of these three regrets. The 2022 regret is increasing, the 2026 regret decreasing. They intersect at **0.495165** with regret 0.024008 per game. The 2018 regret there is below $2\times10^{-8}$. This proves minimax optimality for those three observed tournaments. It is a hindsight benchmark.

[Other scoring rules](results/daily_scores.csv) · [Unconstrained weights](results/daily_weights.csv) · [Fixed mixtures](results/cup_regret.csv) · [Original study](../apmcm2026-llm-a-worldcup/README.md)

Run `python reanalysis/tournament.py` and `python reanalysis/guarded_forecast.py` from the portfolio root. Both use only NumPy, pandas and the archived probabilities and calendar. The history uses the recorded date as its time unit. Newly scheduled matches with more than six on a date require a larger bound or a different batching convention.

## Can the forecasts set their own bound?

The largest number of simultaneous matches gives a bound in advance. The new rule asks how small that bound can be **today**, after earlier results and all today's predictions have been observed but before any of today's results arrive.

Let $T$ replace $M$ in $\Phi$. Begin at $T=1$ and never decrease it within a run. For expert losses $a(y)$ after hypothetical result vector $y$, choose the smallest $T\ge T_{\mathrm{prev}}$ for which triples $q_i$ exist satisfying

$$L-\sum_i\log q_i(y_i)\le \Phi_T(a(y))\qquad\text{for all }y.$$

This enlarges the search from one mixing line to all positive triples. With $w_j\propto e^{-a_j/T}$, the derivative of $\Phi_T$ is $\log K-H(w)$, and its second derivative is $-\mathrm{Var}_w(a_j)/T^3$. Increasing $T$ preserves earlier feasibility. The arithmetic–geometric mean argument above still applies to $T=\max(T_{\mathrm{prev}},m)$ for $m$ games by giving the unused weight $1-m/T$ to a factor of one. Induction proves that excess cumulative log loss is at most $T\log K$ and $T$ cannot exceed the largest batch so far.

**How close is today's choice to the minimum?** For any probability law $\pi$ on joint outcomes, let $H(\pi_i)$ denote the entropy of its marginal on game $i$. Expected log loss under $\pi$ is at least the sum of marginal entropies. Thus

$$g_\pi(T)=L+\sum_i H(\pi_i)-\mathbb{E}_\pi\Phi_T(a(y))\le0$$

is necessary. The function is convex. A positive value at $s$ with negative derivative rules out all $T<s-g_\pi(s)/g'_\pi(s)$. A linear program minimises expected potential at fixed game marginals to find a useful law. Repeating this calculation raises the lower bound. The upper bound comes from checking all outcome combinations for the triples actually announced. A final move towards the fast forecast uses only slack in those inequalities.

![Cumulative bound and realised regret with a reset at each tournament](figures/adaptive_bound.png)

| Models | History | Fixed bound, fast adaptation, mean loss | Adaptive bound, mean loss | Largest multiplier | Largest cumulative bound |
|---:|---|---:|---:|---:|---:|
| 2 | Restart | 0.92037 | 0.91984 | 2.220 | 1.539 |
| 2 | Carry | 0.93876 | 0.93851 | 1.856 | 1.286 |
| 6 | Restart | 0.93027 | 0.92967 | 2.098 | 3.759 |
| 6 | Carry | 0.94203 | 0.94205 | 2.058 | 3.688 |

With two experts and tournament restarts the cumulative bound is at most 1.539 on the observed paths, compared with $6\log 2=4.159$. The smaller number depends on earlier results and cannot be promised before the tournament. The loss ranking changes slightly in either direction. The bounds apply separately after each restart. Optimisation concerns one date conditional on its history, with no claim of joint optimality across dates.

Run `python reanalysis/adaptive_bound.py` with SciPy 1.15.3 in addition to NumPy and pandas. The code uses a convex epigraph problem with linear constraints in the game logits at fixed temperature. `python reanalysis/verify.py` checks all four saved histories without an optimisation package. It evaluates 5,730 possible result vectors per history, checks violation at tolerance $10^{-9}$ and compares the feasible multiplier with its necessary lower bound at tolerance $10^{-7}$. The sparse laws index outcomes in lexicographic order, using home, draw and away as 0, 1 and 2.

[Model](adaptive_bound.py) · [Out-of-sample scores](results/adaptive_scores.csv) · [Daily bounds](results/adaptive_paths.csv) · [Forecast triples](results/adaptive_predictions.csv) · [Outcome laws](results/adaptive_witnesses.json)
