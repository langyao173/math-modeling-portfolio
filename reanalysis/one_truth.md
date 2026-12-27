# How much can one truthful reply buy?

Consider a compiler allowed two binary questions about a fixed device. Either reply may be false, but at least one is true. The compiler may choose any route whose loss is small enough. A wrong first answer may send it to a different second wire. Can two such replies still help?

**Yes on 10 of 264 simulated program–map pairs.** Four different routes are necessary for a strict improvement. With both questions written in advance, four cases still improve. With three questions and only one guaranteed truth, none improve. These comparisons optimise the thresholds over the full continuous readout box. A second experiment keeps the number of errors fixed and varies the question budget on a specified panel of available cuts.

[Readout model and inputs](../lxb-noise-adaptive-quantum-compiler/alarms.md) · [Preserving a specified decision](reliable_answers.md) · [Continuous calculation](../lxb-noise-adaptive-quantum-compiler/extension/e22_one_truth.py) · [Panel calculation](../lxb-noise-adaptive-quantum-compiler/extension/e23_panel.py)

![Gains with one possible false reply and the number of cases reaching their original target](figures/one_truth.png)

*Left. The ten cases with positive gains from two questions, each with its own choice of thresholds. A square with a dot inside indicates a tie. Right. A separate experiment allows at most one error throughout. On each panel, reach the loss attained by the original two truthful adaptive questions, allowing a change of route. The prewritten questionnaire reaches 128 cases at six questions, 130 at eight and all 264 at nine.*

## Why four routes are necessary

Let a deterministic policy ask $q$ binary questions with at most $q-1$ false replies. Questions may depend on earlier replies. Any early stop can be padded to length $q$ without changing its output. Fix an input. Exactly one transcript is impossible. Starting at the root, always give the opposite of the true answer. Every other transcript has at least one truthful position and can occur.

If two transcripts select the same action, every input can produce at least one of them. The action must therefore meet the claimed guarantee everywhere. It could have been used with no questions. This proves that **a strict improvement requires $2^q$ distinct actions**. More precisely, assign an action to each transcript. The guarantee holds if and only if all inputs where that action fails follow the all-false path to that transcript.

The bound can be attained. For an unknown $x\in[0,1]^q$ choose a corner $a\in\{0,1\}^q$ and pay $\sum_j |x_j-a_j|$. Regret subtracts the cost of the nearest corner. With $q$ questions and up to $e$ false replies, $0\le e\le q$, the optimal worst regret is exactly $e$.

- Ask once per coordinate which side of $1/2$ it occupies. A false reply costs at most one unit, and a truthful reply costs nothing in regret.
- Restrict the inputs to corners. Each corner permits exactly $\sum_{i=0}^e\binom qi$ transcripts, even if the questions adapt to the replies. Each set of flipped positions produces a different transcript. By counting input–transcript pairs, some transcript is compatible with at least this many corners. A ball of Hamming radius $e-1$ contains fewer. For $e=0$ use nonnegativity.

Taking $e=q-1$ gives a strict gain of one over the best constant and uses exactly $2^q$ actions. With a single scalar report and an interval of safe reports for each action, even two questions with one possible error cannot help. Follow the branch for the lower half of the first comparison, then the upper half of a second nontrivial comparison. The same returned action must be safe at both extremes of the report range. A constant question also gives a transcript safe everywhere. This applies to the [cooling menus](chip_menu.md).

## From one truthful comparison to a whole tree

For the [readout score](../lxb-noise-adaptive-quantum-compiler/alarms.md), normalise each wire to $t\in[0,1]$. Loss is the best acceptance probability in the pool minus that of the chosen route. Let $C_w(i,j)$ be the smallest worst loss attainable by choosing route $i$ below a cut on wire $w$ and $j$ above it. At a cut, equality goes to the upper side. Continuity lets us use closed intervals for suprema.

Every regret inequality on this axis is a line from $a$ to $b$, obtained by fixing a competitor and a vertex of the other wires. For the lower segment take all costs at zero and the rising lines. For the upper segment take all costs at one and the falling lines. A rising line $a+ut$ with $u=b-a>0$ and a falling line $c-vt$ with $v=c-d>0$ impose the joint lower bound

$$
R\ \ge\ \frac{av+cu}{u+v}.
$$

Take the maximum of the endpoint costs and all such pair bounds. For any proposed $R$, each rising line supplies an upper limit on the cut and each falling line a lower limit. The bounds say precisely that all limits are compatible with a cut in $[0,1]$. This computes $C$ directly without a threshold grid.

Consider a node whose low and high descendants use sets $L$ and $H$ of routes. Each low descendant must work on the *entire* low half, even outside the region traced by earlier answers. One truthful answer at this node is sufficient for that transcript to be possible. Conversely, every possible transcript has such a node. A common cut on wire $w$ therefore costs

$$
C_w(L,H)=\max_{i\in L,\ j\in H} C_w(i,j).
$$

All prefix upper limits must exceed all suffix lower limits, with equality allowed. Minimise over wires at each node and take the largest node cost. For two questions, enumerate distinct assignments $(a,b,c,d)$ to transcripts 00, 01, 10, 11, where 0 means below. The root splits $\{a,b\}$ from $\{c,d\}$.

- **Adaptive.** Each second comparison has its own wire and cut.
- **Locations fixed.** Both second comparisons use the same wire, with individually chosen cuts.
- **Prewritten.** The second comparison has one cut. It splits $\{a,c\}$ from $\{b,d\}$.

At a strict improvement the cuts are interior. Reusing the root wire in either branch would force one action to cover both extreme faces. Affinity in that coordinate would make it safe everywhere. Dominated routes can be replaced by their dominators. A collision after replacement would imply a constant solution, so the distinctness argument still applies.

## The continuous calculation

All figures are for the same 264 frozen pools, with deterministic routes, no new gate errors and independent readout coordinates in the box. The two-question rows allow up to one false reply. The final row increases the error allowance as well as the budget.

| Questions | Mean worst loss, percentage points | Pools improving on no measurement |
|---|---:|---:|
| None | 11.086224 | 0 |
| One, truthful | 10.365985 | 198 |
| Two, prewritten | 11.081315 | 4 |
| Two, locations fixed | 11.081274 | 4 |
| Two, adaptive | 11.075556 | 10 |
| Three, up to two errors | 11.086224 | 0 |

Each policy is optimised per pool before averaging. The mean gain of 0.010668 percentage points from two adaptive questions is concentrated in a few cases. On HS4, map 1352, the best constant loses 16.2570 points, two prewritten questions lose 15.9860 and the adaptive pair loses 15.4448. The policy asks first whether wire 0 is below 3.454671% readout error.

| First reply | Second comparison | Route below | Route at or above |
|---|---|---:|---:|
| Below | Wire 5 at 2.942186% | 6 | 11 |
| At or above | Wire 2 at 4.237841% | 4 | 1 |

Thresholds shown here are rounded. The full precision policies include the worst loss for each transcript, priced again at the vertices of its two half-boxes. Across the ten improving cases there are 41 distinct successful four-route sets, counted within their own pools. **No pool contains two disjoint successful sets.** Any improving three-question policy with two errors would have to supply two such sets. Each child must work over the whole box whenever at least one reply in that subtree is true, irrespective of how the first reply was obtained. The same obstruction rules out every larger $q$ with only one guaranteed truth.

[All 264 bounds](../lxb-noise-adaptive-quantum-compiler/results/extension/e22_limits.csv) · [Thresholds and individual transcript risks](../lxb-noise-adaptive-quantum-compiler/results/extension/e22_policies.csv) · [All 41 sets](../lxb-noise-adaptive-quantum-compiler/results/extension/e22_quartets.csv)

## Hold the number of errors fixed

A different question is how much of the original two-alarm guarantee can be recovered with **one** possible false reply and extra time. For each program and map, make available all cuts used by three policies in its own pool.

1. The optimal one-alarm rule with correct replies.
2. The optimal adaptive two-alarm rule with correct replies.
3. The adaptive two-question rule allowing one error, when it improves on the constant.

These 961 cuts across pools partition the boxes into 2,973 cells. A cut is a wire and threshold together. A panel has at most seven cuts. All further minima refer to this finite panel, with the continuous input still unrestricted within its box. In particular the panel need not include the best prewritten pair of the preceding calculation.

For each cell and route, evaluate worst loss at the vertices. Define $V(S)$ as the smallest worst loss of a single route over cells in $S$. At any transcript let $A$ hold cells consistent with no lie so far and $B$ those consistent with exactly one. If $T$ is the set giving the received answer truthfully, update

$$
(A,B)\ \longmapsto\ (A\cap T,\ (B\cap T)\cup(A\setminus T)).
$$

At zero remaining questions use $V(A\cup B)$. Otherwise minimise over the next test the worse of its two continuation values, with stopping allowed. For a prewritten list take each possible received word, collect all cells within one bit of it and minimise over routes. More than three copies of a test are unnecessary since a majority of three lets us supply further truthful copies ourselves.

| Maximum questions | Mean worst loss, prewritten | Mean worst loss, adaptive | Adaptive cases reaching target |
|---:|---:|---:|---:|
| 0 | 11.086224 | 11.086224 | 28 |
| 1 | 11.086224 | 11.086224 | 28 |
| 2 | 11.081850 | 11.075556 | 28 |
| 3 | 10.365985 | 10.365985 | 40 |
| 4 | 10.365985 | 10.355854 | 40 |
| 5 | 10.343524 | 9.509712 | 264 |

Loss is in percentage points. The target for each pool is its own two-truthful-alarm minimax loss plus $10^{-8}$ in probability. Seven panels gain from a fourth adaptive question. None of the seven reaches its target until the fifth. The averages describe simulated channel models, with no assertion about elapsed time or the frequency of faulty replies.

## The minimum budget for any number of false replies

For a cell $x$, let $S_x$ contain every retained route that attains the target throughout that cell. A reported answer string can be decoded exactly when the cells still possible have at least one route in common. We permit the decoder to choose a different route on different transcripts for the same input.

| Panels | Adaptive questions | Prewritten questions | Prewritten, one error |
|---:|---:|---:|---:|
| 28 | 0 | 0 | 0 |
| 12 | $2e+1$ | $2e+1$ | 3 |
| 88 | $3e+2$ | $4e+2$ | 6 |
| 2 | $3e+2$ | $5e+3$ | 8 |
| 134 | $3e+2$ | $6e+3$ | 9 |

**Adaptive.** The upper bounds follow by protecting the truthful tree. For the 12 cases in the second row there are two cells with disjoint acceptable routes. For all 224 remaining nonconstant cases there are three cells $x,y,z$ with $S_y$ disjoint from both $S_x$ and $S_z$. No panel test distinguishes $y$ from both endpoints at once. Majority replies among the three keep $y$ consistent and charge at most one error per question. If an endpoint is first eliminated at time $t$, the other endpoint and $y$ have at least $3e+1-t$ errors left between them. They can keep giving identical answers through question $3e+1$. This extends the [prescribed-route argument](reliable_answers.md) to overlapping sets of choices.

**Fixed lower bounds.** If $S_x\cap S_y$ is empty, their two true reply strings must be at least $2e+1$ bits apart. Otherwise a received word can be within $e$ changes of both. Write $D(x,y)$ for the panel positions distinguishing the two cells and $m_j$ for the number of copies of position $j$. Every such pair requires

$$
\sum_{j\in D(x,y)}m_j\ge 2e+1 .
$$

On 262 panels we find $k$ disjoint difference sets and a matching list of $k$ clean questions, with $0\le k\le3$. Repeat each $2e+1$ times. The other two panels admit five pair inequalities in which no test occurs more than twice. Adding them gives at least $\lceil5(2e+1)/2\rceil=5e+3$ questions. Below, positions are numbered from one in the saved panel order. Repetition of an inequality gives it twice the weight.

| Pool | Five difference sets | Multiplicities in panel order |
|---|---|---|
| Toffoli 1349 | {1}, {1}, {2,3}, {2,4}, {3,4} | $(2e+1,e+1,e+1,e)$ |
| Cat 1359 | {1,2}, {1,3,7}, {3,4,5,6}, {4,5,7}, {2,6} | $(e+1,e+1,0,0,e+1,e,e)$ |

**Why the two lists suffice.** Write each as $m=a+eb$. The three positions with $a_j=1$ form a clean questionnaire. If all cells consistent with a received word agree there, use the clean decision. Otherwise two of them differ on a clean position $j$. Their true words are at most $2e$ apart, so $b_j=1$ and they agree on every other position with positive $b$. The same argument with the opposite member of the pair forces every remaining cell to agree on those other positions. The release checks that these positions alone have a common valid route for every possible pattern. This proves sufficiency for all integer $e\ge0$ without assuming pairwise intersection implies joint intersection.

Allowing substitutes saves three prewritten questions on Adder 1348 and one each on Toffoli 1349 and Cat 1359 at one error. The sum across separate pools falls from 1,791 to 1,786, while the adaptive sum stays 1,156. Each pool has its own error allowance.

## Run the decisions

From the compiler project directory, these commands read the published results with the Python standard library. Use 0 for below and 1 for at or above. Comparisons use normalised error $t=(p-0.0044)/0.0556$.

~~~sh
python extension/use_panel.py 1352 qasmbench_hs4_n4 --questions 2
python extension/use_panel.py 1349 qasmbench_toffoli_n3 --fixed-errors 1
~~~

For the first command, replies 0 and 1 select rank 11. For the second, collect all listed comparisons and enter the count of high replies for each. The decoder chooses the smallest rank valid for every cell still possible.

[Panel results](../lxb-noise-adaptive-quantum-compiler/results/extension/e23_panel.csv) · [Questions and trees](../lxb-noise-adaptive-quantum-compiler/results/extension/e23_trees.json) · [All cell sets and proof witnesses](../lxb-noise-adaptive-quantum-compiler/results/extension/e23_proofs.json) · [Decoder](../lxb-noise-adaptive-quantum-compiler/extension/use_panel.py)

In the trees file, each adaptive entry is a rank or a triple containing a zero-based test index and the two continuations, below first. The array is indexed by question budget from zero to five. The fixed entry is one minimum-length schedule at one error. In the proof file the multiplicities for arbitrary $e$ are `base + e * extra` component by component. The two files use the same program and map keys. The proof pairs are cell words in the listed order of tests.

To rebuild, use the [E18–E21 environment and stored corners](../lxb-noise-adaptive-quantum-compiler/alarms.md#files-and-execution). The new calculations add no sampling. They use double precision and distinguish improvements above $10^{-8}$ in probability. The derivations are exact for the model, while numerical comparisons use that tolerance.

~~~sh
python extension/e22_one_truth.py
python extension/e23_panel.py
~~~
