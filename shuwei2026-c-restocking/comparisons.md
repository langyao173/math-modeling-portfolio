# A rule worth testing even when it will never be deployed

[Restocking study](README.md) · [Earlier pilot](../reanalysis/pilots.md#restocking) · [Decision card](results/extension/comparisons/card.csv) · [Lookup program](extension/e15_next.py) · [Exact solution](results/extension/comparisons/exact.json)

A warehouse simulator has a hard limit of 24 calls. A trial compares several rules on a fresh common seed, averaging the same three cases per rule. The decision maker sees their ranking only. Should a rule that will never be deployed occupy any of the budget?

**Yes. Every optimal strategy must open by comparing FROZEN with RO-feat-learn.** There is an optimal strategy that never deploys RO-feat-learn or EDD-median. Both must nevertheless be available in trials. In fact, removing any one of the five candidates from the trial menu strictly raises minimax regret.

## A twelve-call version

Run the same two rules on two distinct random seeds. If FROZEN wins twice, deploy FROZEN. If it wins once, deploy RO-bma-static. If it loses twice, deploy RO-feat-static. This uses 12 calls and has worst average regret **0.010105** on the ten archived conditions. The optimum at 12 calls is 0.010039.

Why can the winner of the trial be a poor choice to deploy? FROZEN beats RO-feat-learn on 25.3–42.0% of the validation seeds and 85.7–90.0% of the test seeds, across the five duration mappings. The comparison helps distinguish the two environment pools. RO-feat-learn itself has the highest population mean in neither pool at any mapping. The two-win decision even has a closed form. If $m$ out of 300 seeds favour FROZEN, the probability of deploying it is $m(m-1)/(300\cdot299)$.

## The optimal 24-call card

| Index | Rule | Used in trials | Candidate for final deployment on this card |
|---:|---|---|---|
| 0 | FROZEN | Yes | Yes |
| 1 | RO-bma-static | Yes | Yes |
| 2 | RO-feat-static | Yes | Yes |
| 3 | RO-feat-learn | Yes | No |
| 4 | EDD-median | Yes | No |

Draw each new seed uniformly without replacement. Rank the requested rules by decreasing mean utility, using the smaller index first for a tie. The first round costs six calls. A report of **03** means rule 0 beat rule 3. Repeat the same comparison. After **30**, compare rules 0, 1, 3 and 4 on a new seed instead. These two second decisions are forced at the optimum too.

~~~bash
python extension/e15_next.py
python extension/e15_next.py 03
python extension/e15_next.py 03 30 0413
~~~

The program needs only the standard library and the saved exact solution. The third command reaches the 24-call cap. It selects rule 0 with probability 0.967617 and rule 1 otherwise. The [85-row card](results/extension/comparisons/card.csv) covers every reachable history, including the initial decision. Only two histories require a random final choice. The other is 03 03 30 30, with probability 0.525770 on rule 1 and the rest on rule 2. The mean cost across the ten conditions is 21.51 calls.

## Where the gain comes from

A seed has five rule utilities. The trial observes a rank ordering of any subset of two to five rules, at a cost of three calls for each included rule. The next trial must use a new seed. The terminal action may deploy any rule, including one never measured. Its score is its mean over all unused seeds. Regret subtracts this score from the largest full-pool rule mean. Average across trial outcomes and any policy lottery within a condition, then take the largest regret over the ten combinations of pool and duration mapping.

| Hard cap | Decision family | Worst mean regret |
|---:|---|---:|
| 0 | Fixed deployment lottery | 0.019637 |
| 24 | Earlier complete-round menu, with 6 calls left unusable | 0.012065 |
| 18 | Two forced static triples, with an optimised rank decision | 0.009169 |
| 24 | Same two triples, then an optional two-rule trial | 0.007184 |
| 24 | Trial rules restricted to 0, 1 and 2 | 0.007742 |
| 24 | Fixed trial schedule with rank-dependent final choice | 0.006527 |
| 24 | Adaptive pairs only | 0.006456 |
| 24 | All trial menus, final choice restricted to 0, 1 and 2 | **0.005967** |
| 24 | All trial menus and all final choices | **0.005967** |

The earlier pilot chose the best observed mean and required all three static rules together. The first change above uses less numerical information from a trial but learns a different final choice. The second spends the six remaining calls on a comparison. The fixed-schedule control optimises over all 2,682 multisets of trial menus, including no trial, and permits randomisation across schedules. A fixed order of trials loses nothing in this control because their seeds are exchangeable.

![Pilot design and predictions on disjoint seed folds](../reanalysis/figures/diagnostic_tests.png)

At the 24-call cap the earlier menu, adaptive pairs and the full adaptive design have worst regrets **0.014092, 0.008606 and 0.008560** on held seed blocks. The two-duel rule costs only 12 calls and gives 0.012022. The full table contains [all five blocks](results/extension/comparisons/seed_results.csv) and [means by condition](results/extension/comparisons/seed_means.csv). Use a permutation of 300 seed positions with seed 20261227, allocating residues modulo five. The same 60 seed IDs are held out across both pools and every mapping. Design the policy on the other 240. Draw trials without replacement from the held block and score on its remaining seeds, using that block's best full mean for comparison. Average the five regrets within a condition before taking the maximum. These are exploratory comparisons within the simulator. The simple two-duel rule was identified on the full archive.

A separate [mapping experiment](results/extension/comparisons/omitted.csv) removes both pools at one duration mapping when designing a policy. The worst omitted regret increases to 0.013663 for the three-terminal adaptive card and 0.012360 for the fixed schedule. The exact optimisation below pertains to the ten archived conditions, including the conditions named test. New environments or a change in the duration model can alter the decision.

## Why counting histories suffices

An observation records both the tested menu and its order by naming its members best first. There are 320 possible observations. A particular history $h$ of $t$ reports has one compatibility set $C_i$ of seeds per report. We need the number $N(h)$ of assignments of **distinct** seeds to these positions. Inclusion–exclusion on coincidences gives

$$
N(h)=\sum_{\mathcal P}
\prod_{B\in\mathcal P}(-1)^{|B|-1}(|B|-1)!\,
\left|\bigcap_{i\in B}C_i\right|.
$$

The sum is over set partitions of the $t$ positions. To see the coefficient, expand a signed sum over permutations on those positions. Each cycle requires the indices in it to agree. For a given assignment, permutations within an equality class of size greater than one cancel in pairs, leaving only assignments of distinct seeds.

For one condition, let $T_j$ be the sum of the 300 utilities of rule $j$. Let $S_j(h)$ sum the sampled utilities across all compatible assignments, counting every sampled position. Compute it by the same expansion, replacing one block count at a time with the sum of that rule's utilities in the intersection multiplied by block size. With $M=\max_j T_j/300$, the joint contribution to expected regret on stopping with $j$ is

$$
L_j(h)=\frac{N(h)\{(300-t)M-T_j\}+S_j(h)}{(300-t)(300)_t},
$$

where $(300)_t$ is a falling factorial. This is for **one specified report sequence**. Its probability is already included. The expression is symmetric in the reports. Even for adaptive menus, conditioning on a possible path fixes the chosen actions. Their selection adds no further information about unobserved seeds. Thus one can share a continuation calculation among histories with the same multiset of reports.

## The lower bound and the attaining policy

A 24-call experiment has 114,816 affordable multisets including the empty one. Fix weights $w$ over the ten conditions. At a history minimise between the five stopping values $\sum_e w_e L_{ej}(h)$ and, for each affordable trial, the sum of optimal child values over all its possible rankings. Every random policy has weighted regret at least the root value. Therefore that number is also a lower bound on worst-condition regret.

The matching distribution puts approximately 0.129832, 0.521593 and 0.348575 on validation at $(0.75,0.5)$, validation at $(1.5,0.5)$ and test at $(1.5,0.5)$. The decision card attains **0.00596729490973606** at all three and no more elsewhere. The exact calculation uses the decimal utility strings in the two archived trial files. It derives the mixture over three trees and the condition weights by solving matching equalities, then computes the lower bound over **all** affordable actions by integer backward induction. This proves equality in the specified experiment.

At the root the second best action under these weights costs an extra 0.00003319 in weighted regret. Any minimax policy choosing it with positive probability would exceed the bound. Both first outcomes have positive weight and their second decisions have strict gaps too. The [exact file](results/extension/comparisons/exact.json) includes those gaps and lower bounds after removing each candidate from trials or deployment separately.

## Calculations

~~~bash
python extension/e12_decisions.py
python extension/e13_exact.py
python extension/e14_seed_transfer.py
python extension/e15_next.py --export
~~~

Use Python 3, NumPy, pandas, SciPy and SymPy. The [rank engine](extension/e11_comparisons.py) builds the state space and alternates a finite minimax linear program with a best response. The [budget comparisons](extension/e12_decisions.py) give [all restrictions](results/extension/comparisons/summary.csv), [condition-level outcomes](results/extension/comparisons/conditions.csv) and [policy trees](results/extension/comparisons/policies.json). The [integer calculation](extension/e13_exact.py) covers the 24-call optimum and forced openings. Other numerical comparisons use floating point. The [seed experiment](extension/e14_seed_transfer.py) records its [partition](results/extension/comparisons/seed_folds.csv).
