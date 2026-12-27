# What is one early result worth?

Suppose all matches on a date must receive separate probability triples before any of their results arrive. One match may be moved forward, forecast and settled before the other triples on its date are due. Which match should it be? The choice can be made without using any scores, provided the two expert forecast tables are fixed in advance.

This is a scheduling experiment on the [archived match probabilities](../apmcm2026-llm-a-worldcup/results/extension/e2_match_level_predictions.csv). We take the refitted contest features and the model combining those features with Elo, restart at each tournament and use natural logarithms. All forecasts and fixture identities are frozen under hypothetical outcomes, including knockout matches. Future fixtures would ordinarily depend on the results. We therefore also solve a second game where tomorrow's probabilities are completely unknown.

[Backward calculation](batch_game.py) · [Daily value intervals](results/minimax_bounds.csv) · [All candidate releases](results/release.csv) · [Rolling forecasts](results/minimax_realtime.csv)

## The scheduling game

Let $p_{ij}$ be expert $j$'s probability triple for game $i$ today. Let $P_j(y)$ be the product of its probabilities of outcomes $y$ across the date. This product expresses the sum of match log losses. It makes no stochastic independence assumption about real scores. The public action is a triple $q_i$ for each match, with product $Q(y)$.

Record the experts' cumulative log likelihood ratio $x=\log(P_1^{\rm past}/P_0^{\rm past})$. Set aside the public forecast's cumulative regret against expert zero. The remaining value after the final match is $V_{T+1}(x)=\max(0,x)$. For a fixed future board work backwards,

$$
V_t(x)=\min_{q_i}\max_y\left[
\log\frac{P_0(y)}{Q(y)}
+ V_{t+1}\left(x+\log\frac{P_1(y)}{P_0(y)}\right)\right].
$$

The opening value $V_1(0)$ is the smallest attainable worst final regret to the better expert. There are $3^{232}$ full outcome sequences over the three tournaments. The recursion only needs one real state and at most 729 constraints at once. Each value is nondecreasing, convex and 1-Lipschitz. For convexity, the expression before minimisation is jointly convex in $x$ and the public triples. The lower bound $\max(0,x)$ follows by taking expectations under each expert's product law separately.

### Two witnesses at every grid point

**Upper.** Parameterise the triples by logits. At a fixed state, the worst expression is a sum of log normalisers plus the maximum of affine functions. Search for logits with a linear epigraph constraint for each outcome vector. Regardless of the solver's status, evaluate the resulting triples against *every* vector, using the next upper curve. Between successive grid points take the normalised geometric interpolation of each triple. Its log loss is at most the interpolation of the two losses by Hölder's inequality. The corresponding chord is therefore an achievable upper bound. Outside the grid use the endpoint strategy with slope zero on the left and one on the right.

**Lower.** Any joint outcome law $\pi$ lower-bounds the game by replacing the maximum with expectation. For each match, expected log loss is at least the entropy of its true marginal under $\pi$. Order each triple by $p_{i1}/p_{i0}$ and couple the proposed marginals by the same uniform variate. Its breakpoints give at most $2m+1$ outcome vectors for $m$ matches. At six matches this is 13 instead of 729. Any such law gives a valid lower bound. A common uniform variate tends to align large likelihood ratios, which is useful against a convex continuation.

At a knot $x$, take the active affine lower function of the next stage at each shifted state. Averaging their intercepts and slopes under the coupling and adding expected log base probability and marginal entropies gives a supporting lower line valid for all states. Keep the maximum of these lines and $\max(0,x)$. To refine the grid, compare a chord computed on the lower continuation with the larger of the two endpoint lower lines. Bisect until the local gap is below $10^{-5}$. The final upper curve propagates upper continuations separately. The brackets reflect actual feasible forecasts and lower laws in floating point, rather than solver stopping tolerances.

### When every match can update the next one

A completely sequential forecaster can express any joint law by conditional probabilities. Its sharp regret is
$$
\log \sum_y\max\{P_0(y),P_1(y)\}=\log(1+\mathrm{TV}(P_0,P_1)),
$$
where $y$ now ranges over the entire fixed board. Normalise the pointwise maximum to attain this value. A smaller bound would require probabilities summing to more than one. We evaluate it by the same recursion with one match per batch. This also explains why either release order on a two-match day has the same value.

## Which result should arrive first?

Enumerate all 215 candidates on dates with at least two matches. For each candidate replace that date by two batches. Post its triple first, observe its result and then post the others together. Keep the rest of the calendar unchanged. For each tournament the winning candidate's upper value is below the lower values for all other candidates.

![Three information schedules with frozen forecasts and the real-time continuation bound in 2026](figures/match_access.png)

| Tournament | Daily batches | Best match to move forward | With one early match | Fully sequential |
|---|---|---|---|---|
| 2018 | [0.79498, 0.79511] | Colombia vs Japan, 19 June | [0.76360, 0.76374] | [0.48004, 0.48016] |
| 2022 | [0.93759, 0.93772] | Cameroon vs Serbia, 28 November | [0.86910, 0.86923] | [0.50585, 0.50598] |
| 2026 | [1.34201, 1.34221] | Canada vs Qatar, 18 June | [1.27339, 1.27360] | [0.65032, 0.65054] |

All endpoints are rounded outwards. Log-loss regret is cumulative, in nats. In 2026 the best choice is on a four-match day. Even the best choice from a six-match day, Japan vs Sweden, leaves regret of at least 1.27728. Canada vs Bosnia and Herzegovina has the largest total variation between expert triples, 0.3981, narrowly ahead of 0.3962 for Canada vs Qatar. Yet the value of observing the former early is at most 0.00400 versus at least 0.06841 for the latter. Information is worth more when other pending forecasts can use it.

## A rule using only the current day's probabilities

For a given date, a forecaster might know that one result can be revealed ahead of the rest, without knowing the probabilities of any future matches. Form the midpoint law $m_i=(p_{i0}+p_{i1})/2$ and the score $Z_i=(p_{i1}-p_{i0})/m_i$ on the three outcomes of match $i$. Under $m_i$ this score has mean zero. Let $Q_i$ be its quantile function. Rank matches by

$$
C_i=\sum_{j\ne i}\int_0^1 Q_i(u)Q_j(u)\,du.
$$

This takes only pairwise comparisons. The sum rewards a disagreement on one match that can interact with disagreements on the other matches that same day. The common quantile is a coupling in the worst-case calculation, not a proposed model of dependence between football results.

### Why this expression appears

Shrink both forecasts towards the midpoint, $p_{i0}^{(\epsilon)}=m_i(1-\epsilon Z_i/2)$ and $p_{i1}^{(\epsilon)}=m_i(1+\epsilon Z_i/2)$. Let $F$ denote a convex continuation twice continuously differentiable near $x$, with $g=F'(x)$ and $h=F''(x)$. For one batch the simultaneous value minus the value when match $i$ is settled first is

$$
\epsilon^2 h C_i+o(\epsilon^2).
$$

Here is a derivation. Write $R_i$ for the log likelihood increment. The batch value has the dual form

$$
\max_\pi\{\mathbb E_\pi F(x+\sum_i R_i)-\sum_i \mathrm{KL}(\pi_i\Vert p_{i0}^{(\epsilon)})\}.
$$

The lower inequality follows by taking expected log loss. Equality follows from the optimality conditions for the convex epigraph problem. Multipliers of the active outcome constraints sum to one, and stationarity in the logits matches their marginals to the announced probabilities.

Expand $F$ to second order. The constant is $F(x)$. The linear term minus the divergence penalty has maximum $\sum_i\log\mathbb E_{p_{i0}^{(\epsilon)}}\exp(gR_i)$, attained by separate exponential tilts. Its leading term is $\epsilon^2 g(g-1)\sum_i\mathbb E_{m_i}Z_i^2/2$. It is unchanged by splitting the date.

For the quadratic term, $R_i=\epsilon Z_i+O(\epsilon^3)$ uniformly. Any optimal marginals converge to $m_i$ because the divergence penalties force this at zero. Among those limiting marginals the largest mean square of the sum is attained by ordering all scores with one uniform variate. Swapping discordantly paired values increases the product, and the common ordering maximises all pair products at once. Coupling the exponentially tilted marginals in that order attains the expansion. Thus the quadratic term is $\epsilon^2 h\,\mathbb E(\sum_i Q_i(U))^2/2$. In the two-stage problem the first score and the rest appear in separate expansions. Only the cross terms involving $i$ disappear, giving the formula. The result is local. It need not describe a kink in a finite-board continuation.

A controlled [shrinkage experiment](weak_signal.py) uses the smooth continuation $F(x)=\log(1+e^x)$ at zero, so $h=1/4$. It covers every candidate on dates with at least three matches. The median upper bound on absolute error relative to the quadratic prediction drops from 3.00% at full disagreement to 0.049% at one eighth and 0.0031% at one thirty-second. [All scales](results/small_disagreements.csv)

![Error in the quadratic prediction and the cost of the ten least successful early choices for each rule](figures/early_information.png)

### On the full three-tournament boards

There are 46 dates with at least three matches. Compare possible early choices on the **same date**, leaving all other days simultaneous. Recompute overlapping value brackets with finer grids until one candidate's upper value lies below its rivals' lower values. The [pairwise score](early_result.py) selects this candidate on **45 of 46 dates**. Choosing the largest individual total variation picks it on 40. On 21 November 2022, the covariance rule chooses England vs Iran. Senegal vs Netherlands has a smaller minimax cost by less than 0.000006 nats. The rule uses only today's triples. We designed it while exploring these same boards, so the count is descriptive.

The comparison is between rankings *within* a date. The value of an entire date can depend on future fixtures and the path to that date. Among all dates in 2026 the largest covariance score favours Japan vs Sweden, while the full backward calculation favours Canada vs Qatar. [Refined intervals and both rankings](results/within_day.csv) · [Schedule experiment](release_game.py)

## If tomorrow's probabilities are unknown

Suppose the remaining batch sizes are known and all future expert triples can be arbitrary positive distributions. If their maximum batch size is $M>0$, the sharp future continuation is

$$
U_M(x)=M\log(1+e^{x/M}).
$$

The [weighted geometric mean argument](tournament.md#a-bound-at-the-end-of-every-match-day) gives the upper bound with weights proportional to $(1,e^{x/M})$. For the lower bound, make all days uninformative except a day of size $M$. On the other days the adversary can obtain nonnegative incremental regret against the identical experts. On the large day let the experts concentrate on two opposite results in every match. The two products of announced probabilities have geometric means $a,b$ with $a+b\le1$. Balancing $-M\log a$ against $x-M\log b$ gives $U_M(x)$. Strict positivity permits the concentrated forecasts as a limit. If no games remain use the terminal maximum.

The [real-time rule](future_boards.py) observes today's actual forecasts and applies just **one** batch step to the sharp unknown-future continuation. Add the already incurred regret against expert zero. The resulting bound on eventual regret can only decrease as boards and then outcomes arrive. In 2026 it moves from 3.273 after the penultimate six-match day to 1.290 when the final six-match board is known. The [saved calculations](results/minimax_continuation.csv) include the actual conditional lower and upper values at every date.

On the recorded outcomes the real-time mean log loss is 0.92139. The earlier [adaptive potential](tournament.md#can-the-forecasts-set-their-own-bound) gives 0.91984. A better worst-case continuation need not lower realised loss. The frozen-board strategy gives 0.91959 but uses future forecasts, so it is a different information experiment.

## Calculations

Run from the repository root using Python 3.13.5, NumPy 2.3.2, pandas 2.3.1 and SciPy 1.15.3. Limit BLAS to one thread per process when running the parallel release sweeps.

~~~sh
python reanalysis/batch_game.py --check
python reanalysis/batch_game.py
python reanalysis/release_game.py
python reanalysis/early_result.py
python reanalysis/weak_signal.py
python reanalysis/future_boards.py
~~~

The first command uses the stored [2018](results/minimax_2018.npz), [2022](results/minimax_2022.npz) and [2026](results/minimax_2026.npz) strategies without a numerical optimiser. It rebuilds both envelopes and the [realised paths](results/minimax_predictions.csv). Each array is keyed by date. Rows contain the log likelihood state followed by the ordered home, draw and away probabilities for every game. The remaining commands regenerate the strategies, scheduling results, local comparisons and [real-time triples](results/minimax_realtime.csv). The two release sweeps use six worker processes.
