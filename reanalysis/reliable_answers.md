# Five questions when one answer may be wrong

A buyer reports one thermal weight. A device reports whether a wire's readout error has crossed a threshold. In either setting two successive comparisons can determine a decision. Suppose one reply can be incorrect, at an unknown time and in either direction.

**Five comparisons suffice, and every decision that genuinely needs two comparisons without errors requires all five in the worst case.** The result applies even when the final output has just two possible values. On 137 of the compiler's 264 rules, asking a fixed list of questions would require nine.

[Interactive question procedure](reliable_answers.py) · [All 268 rules at zero, one and two errors](results/reliable_answers.csv) · [Cooling menus](chip_menu.md) · [Compiler policies](../lxb-noise-adaptive-quantum-compiler/alarms.md)

## An example

On HS4, map 1345, use route 1 if both wire 2 and wire 6 have sufficiently high error. Use route 6 otherwise. The thresholds are approximately 4.046099% and 4.236577% respectively. One answer to either question leaves a branch on which both decisions are possible.

Ask about wire 2 twice. Agreement settles that comparison. If wire 6 still matters, ask about it until one answer occurs twice. If the first two replies disagree, ask about wire 2 once more. The error is now spent and one question about wire 6 is enough. This last path takes only four comparisons. The longest path takes five.

The model of error is important. The underlying vector stays fixed, a comparison tests one coordinate against a real threshold, and at most $e$ binary answers in total can be flipped. The guarantee allows an adversary to choose flips after seeing the questions. It cannot repair a drifting quantity or a permanently biased instrument. In the cooling example the reported number can already differ from the true preference within the published radius. The additional flips occur when comparing that fixed report.

## Minimum depth with adaptive questions

Consider a prescribed deterministic function on a Cartesian product of intervals. Fix a consistent convention at each cut, with equality assigned to the upper interval as in our code. The policies here are finite threshold trees. Write $d$ for the smallest worst-case depth without errors. When $d\le2$, the minimum depth allowing $e$ errors is

| Clean depth | Protected depth | One error | Two errors |
|---:|---:|---:|---:|
| 0 | 0 | 0 | 0 |
| 1 | $2e+1$ | 3 | 5 |
| 2 | $3e+2$ | 5 | 8 |

**Upper bound.** Repeat the first comparison until one answer occurs $e+1$ times. That answer must be correct. If the minority appeared $m$ times, then exactly $m$ errors have been spent. The second comparison costs at most $2(e-m)+1$ more. The sum is at most $3e+2-m$. The same accounting gives an upper bound $d+(d+1)e$ for a clean tree of any positive depth.

**Two different outputs.** Two fixed inputs needing different outputs can produce a common transcript for $2e$ questions. Whenever their truthful replies disagree, charge the discrepancy to one input with remaining error allowance. The two allowances cover all possible disagreements. This gives the depth-one lower bound.

**Three different outputs.** Choose three inputs needing pairwise different outputs. Return the majority of their truthful replies to each question. At most one discrepancy is charged per question. If no input has exceeded its allowance after $3e+1$ questions, the output is ambiguous. Otherwise let question $t$ be the first time a count reaches $e+1$. The other two inputs together have spent at most $t-e-1$ errors. Their remaining allowances sum to at least $3e+1-t$, so they can give identical replies through question $3e+1$.

**Only two outputs, but two questions needed.** There exist inputs $x,y,z$ for which $x,z$ require one output, $y$ requires the other and each coordinate of $y$ lies between the corresponding coordinates of $x,z$. Otherwise each output class contains the coordinate box between any two of its points. Recombining coordinates one at a time shows each class is a product of intervals. Two nonempty disjoint boxes partitioning the domain must be separated in a single coordinate. For the finite threshold partitions here that gives a single comparison, contrary to the hypothesis.

For this triple, a threshold on any one coordinate can never single out $y$. Under majority replies $y$ therefore makes no discrepancies. The first eliminated input, if any, must be an endpoint, leaving two different required outputs. The same counting proof forces $3e+2$. For HS4 take one input high on both wires and the other two high on just one wire each. The high-high input is coordinatewise between the others.

## If all questions must be chosen in advance

A boundary is essential when, with all other coordinates fixed, crossing it changes the output on some neighbouring cells. Let $b$ count distinct essential coordinate–threshold pairs. Each pair must occur at least $2e+1$ times on a fixed questionnaire. Otherwise two sufficiently close points across that boundary give truthful reply strings at distance at most $2e$. They permit the same received string after errors. Repeating each essential test $2e+1$ times and decoding by majority suffices, so the fixed minimum is exactly $b(2e+1)$.

## Cooling with uncertain reports

For each of the four [optimal menus](results/chip_menu.json), the prescribed thresholds divide the allowed report range into three or four ordered intervals with distinct actions. The first question can split the ordered cells into two groups of at most two. This gives the following budgets when one reply may be false.

| Width condition | Maximum error in the initial report, percentage points | Archive rows | Adaptive | Fixed |
|---|---:|---|---:|---:|
| Free, at most three designs | 2.077503 | 312, 93, 558 | 5 | 6 |
| Free, full catalogue | 2.174214 | 312, 103, 85, 558 | 5 | 9 |
| Common, at most three designs | 1.938165 | 312, 91, 558 | 5 | 6 |
| Common, full catalogue | 1.948278 | 312, 91, 82, 558 | 5 | 9 |

Here the five-question lower bound also holds if **any design meeting the original tolerance** may be returned. Each design's safe set of reports is an interval. A minimum cover of $m$ intervals has $m$ ordered witness points no two of which fit in a single safe interval. To construct them, begin at the left endpoint, then choose the next point just beyond the farthest reachable right endpoint, before any strictly larger boundary. The catalogue is finite, so one can choose the step small enough that the intervals containing this point are exactly those covering a sufficiently short next segment. Continue until the end. Greedy covering supplies the matching upper bound.

Two designs already fail with exact reports and full preference information. At the larger radii even three designs fail by the strict three-design bounds. Thus the three-input argument applies to the welfare target, and adjacent witnesses also give the fixed-question lower bound. When a width must be common it is chosen before the questions.

## Readout alarms

Use the [continuous minimax rules](../lxb-noise-adaptive-quantum-compiler/results/extension/e19_leaves.csv). If the optimal loss matches a shallower rule within $10^{-8}$, use that shallower rule. The compiler must preserve the prescribed route for every input despite the reply errors. This statement concerns the actual policy. [Allowing a different route within a loss limit](one_truth.md) leads to a second problem. On the specified panels this saves prewritten questions on three programs and maps. The adaptive minimum stays unchanged.

| Clean depth | Essential thresholds | Rules | Adaptive, one error | Fixed, one error |
|---:|---:|---:|---:|---:|
| 0 | 0 | 28 | 0 | 0 |
| 1 | 1 | 12 | 3 | 3 |
| 2 | 2 | 87 | 5 | 6 |
| 2 | 3 | 137 | 5 | 9 |

Among the 224 depth-two rules, **107 have only two distinct route outputs**. Their lower bounds use the coordinatewise middle input. Summing worst-case question counts over the 264 separate problems gives 1,156 for adaptive questions and 1,791 for fixed questions at one error. Each run gets its own error allowance. These are comparison counts, with no conversion to hardware time.

## Try the questions

Run from the repository root. Reply `y` or `n`. The displayed percentages are rounded to ten decimal places. The source tables retain the rational thermal cutoffs and numerical readout thresholds.

```sh
python reanalysis/reliable_answers.py --chip free_unlimited --errors 1
python reanalysis/reliable_answers.py --wire 1345 qasmbench_hs4_n4 --errors 1
python reanalysis/reliable_answers.py --wire 1363 qasmbench_hs4_n4 --errors 2
```

Running `python reanalysis/reliable_answers.py` without a case regenerates the table. It collapses redundant boundaries, constructs a minimum-depth decision tree and enumerates all reply changes up to the stated allowance on every cell for $e=0,1,2$. The calculations use only the Python standard library.
