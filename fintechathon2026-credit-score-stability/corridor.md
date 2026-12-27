# Can the first score preserve an option that will matter next month?

The [two-period frontier](thresholds.md) lets the first decision see the second batch. Here the first decision sees only the first scores, their stability flags, the required first list and a forecast interval calibrated on other development folds. The next list and its stability flags are hidden until the second decision.

In the three Strong S development folds, a current-batch rule breaks **49** stability promises. A rule protecting both sides of a forecast interval attains the hindsight minimum of **40**, changing 347 first scores relative to the current-batch rule. An exploratory rule that learns which side to protect also reaches 40, changing **26**. Only the first of these two improvements has a guarantee for both sides of every cutoff in the interval.

[Band experiment](results/extension/e10_corridor.csv) · [Every fold and exposure cap](results/extension/e11_insurance.csv) · [Pooled decisions](results/extension/e12_pooled.csv) · [Directional comparison](results/extension/e12_direction.csv)

![Width of the forecast interval, minimum number of rows changed and minimum total movement for Strong S](../reanalysis/figures/score_intervals.png)

## E10. A sufficient condition for a first decision to match hindsight

Use the original stable-flow gate, one percentage point radius $r$ and a fixed top-decile list at each update. Outside the gate scores remain at their raw values. Inside the gate count a broken promise when the new score differs from the preceding score by more than $r$. Scores are integer ticks of $10^{-12}$. A protected score must be at least $t+\delta$ and any other score at most $t$, where $\delta=1000$ ticks. Each first row has at most one successor.

Suppose fixed first scores allow cutoffs $t\in[l,h]$. Momentarily let each row choose its own cutoff. Its possible rank interval is $[l+\delta,1]$ on the top list or $[0,h]$ elsewhere, writing 1 for the full score scale. For a gated row, intersect this with the previous score plus or minus $r$. If empty, count a forced exception and restore its rank interval. For an ungated row keep the raw score alone. Denote the resulting interval by $J_i=[L_i,H_i]$.

At a given future cutoff $z$, a gated successor on the top list can keep its promise if the first score $x_i$ is at least $z+\delta-r$. A gated successor off the list requires $x_i\le z+r$. If no point of $J_i$ can meet the requirement, the corresponding exception is unavoidable in the two-period count. Breaking an optional first promise can save at most one successor and costs one immediately.

**The joint requirement.** Choose one first score preserving every attainable successor promise for every $z\in[A,B]$. For a given row drop subscripts and tighten $J$ to $[P,Q]$ where

$$
P=\begin{cases}
L & H<A+\delta-r,\\
\max\{L,\min(H,B+\delta-r)\} & \text{otherwise},
\end{cases}
\qquad
Q=\begin{cases}
H & L>B+r,\\
\min\{H,\max(L,A+r)\} & \text{otherwise}.
\end{cases}
$$

For example, the hardest attainable top requirement is the smaller of $H$ and $B+\delta-r$. When even the easiest is out of reach it imposes no restriction. The lower-list argument reverses the inequalities.

Require all intervals to be nonempty and $\max_{\rm off} P_i\le\min_{\rm top} Q_i-\delta$, with endpoints clipped to the score scale. Choose a common first cutoff in this interval. Project each raw score onto its allowed interval and then enforce its side of the cutoff. The sum of absolute changes is minimised by clipping an order statistic to the common range. With $m$ off-list rows, use the $m$-th smallest projected score after subtracting $\delta$ on the list. The slope of the objective starts at $-m$ and increases by one at each of these values.

If all cutoffs allowed by the second fixed scores lie in the forecast interval, the first decision attains the individual lower bound at **every** such cutoff. After observing the second group, sweep the threshold crossings to minimise the remaining exceptions. This attains the joint hindsight optimum. Multiple successors of one row, unequal penalties or an empty common interval would require a new argument.

### What was known when

For each development fold, use the other two folds of that model. For the previously examined historical cohort use all three development folds. Record the interval of second cutoffs minus the first lower endpoint in each calibration fold. Centre the new forecast at the current first lower endpoint plus the integer midpoint of the extreme calibration shifts. Test half-widths 0, 0.25, 0.50, 0.75 and just under 1 percentage point. The final tick value is 9,999,999,500. E9 supplies the first list quotas. Each decision uses only its prescribed quota. The data split is by development fold, without a claim that the calibration folds chronologically precede it.

| Strong S, development | No band | Point | 0.25 pp | 0.50 pp | 0.75 pp | Almost 1 pp |
|---|---:|---:|---:|---:|---:|---:|
| Exceptions, both sides | 49 | 47 | 42 | 40 | 40 | 40 |
| Changed first scores | 0 | 132 | 239 | 347 | 457 | 618 |
| Exceptions, learned direction | 49 | 47 | 42 | 40 | 40 | 40 |
| Changed first scores | 0 | 15 | 19 | 26 | 38 | 92 |

At 0.50 pp the forecast contains the entire actual cutoff interval in all eight model-by-cohort cases. This width was examined alongside the others. It does not have a prospective coverage guarantee. All policies act on model scores, with no default outcomes or claims about the effects of credit decisions.

## E11. How much should the first scores move?

Consider a stress experiment at an arbitrary fixed second cutoff within the forecast band. Allow each current account at most one gated successor, assigned independently to either side or absent. Measure excess above the best two-period count at that cutoff. The shared first cutoff chosen above is also a current-batch minimiser on all eight cases. Keep it and the minimum number of first exceptions fixed.

For a current score $x\in J$, the cutoffs where it loses an attainable promise are the following closed integer intervals, intersected with $[A,B]$.

| Future assignment | Lower tick | Upper tick |
|---|---:|---:|
| Top | $x+r-\delta+1$ | $H+r-\delta$ |
| Off-list | $L-r$ | $x-r-1$ |

When $B-A\le2r-\delta$ at most one interval per row can be nonempty. At a given cutoff an adversary can assign every exposed row to its vulnerable side. Thus the largest overlap is exactly the worst excess in this stress experiment. A real second list need not admit all such assignments. With its cutoff also free to optimise within the band, overlap is an upper bound on excess over hindsight.

**Optimising distance.** A first score can be moved partway toward its fully protected value. This shortens its vulnerable interval from one end. Any movement past the fully protected value can be omitted. Movement away from protection only enlarges the original exposure. A retained interval saves its length in ticks relative to full protection, with a possible bonus for leaving the score untouched when the exposed interval was clipped by the forecast boundary.

Represent intervals as half-open. It suffices to use their original endpoints. Within any cell between successive endpoints, sample a tick uniformly and assign its active set to the whole cell. This keeps the overlap cap and the prefix or suffix form, preserves expected retained length and never loses an untouched-row bonus. Some resulting endpoint solution is at least as good.

Send $k$ flow units through the sorted endpoints. Idle edges carry no cost. A shortcut retains a vulnerable interval and earns the saved movement. All variants for one row share a private unit-capacity edge at the fixed end. A family with overlap at most $k$ can be assigned to $k$ paths by taking the next available path in start order. Conversely each path uses disjoint intervals. Integer minimum-cost flow therefore gives the **least total absolute movement** at each cap. To minimise changed rows first, add a bonus larger than the sum of all possible movements to each untouched row. [Flow and exact integer costs](extension/e11_insurance.py)

Fold caps may differ. Minimise over splits of an aggregate cap by adding the separate curves, breaking ties by the vector of caps. At cap 20 on Strong S development, the fewest-row solution changes 278 scores and moves 250.85 percentage points in total. Minimising distance alone changes 324 and moves 246.17. They have the same stress allowance, yet produce 40 and 42 exceptions in the observed histories. The second batch plays no role in the tie break.

## E12. Is one direction enough?

On each completed calibration fold, use its actual second cutoff range to ask whether lowering first scores alone or raising them alone would reduce exceptions versus the current-batch rule. Retain each direction with a positive summed reduction. On a target fold use **only** those directions of its forecast-based adjustment. This chooses lowering for Strong S and neither direction for the reference model. We developed this comparison after inspecting the histories. The rule is exploratory, and the band theorem applies only to the directions retained.

| Model and group, 0.50 pp | Current exceptions | Hindsight minimum | Both sides, rows moved | Learned direction, rows moved | Learned exceptions | Rows needed with foresight |
|---|---:|---:|---:|---:|---:|---:|
| Strong S, three folds | 49 | 40 | 347 | 26 | 40 | 9 |
| Strong S, historical | 22 | 21 | 116 | 10 | 21 | 1 |
| Reference, three folds | 29 | 29 | 243 | 0 | 29 | 0 |
| Reference, historical | 14 | 14 | 103 | 0 | 14 | 0 |

The gap between 26 and 347 measures the cost of insuring both directions on these inputs. With one-sided protection, 239 promises can still be exposed across the three independent fold stresses. With full protection none are exposed. The nine-row comparator sees the future, holds the same first cutoff and minimum first-exception count, and sweeps endpoints with their adjacent ticks. Between crossings the counts are constant and movement is affine. The archived hindsight exception count is attained under these additional restrictions.

### Run the study

The [public example](extension/e11_example.py) checks every successor assignment on five artificial rows at five cutoffs. It also enumerates 2,084 integer score vectors in four small movement problems. The full experiment reads the restricted tables described in [the earlier study](thresholds.md#inputs) and publishes only aggregates.

~~~sh
python extension/e11_example.py
python extension/e10_corridor.py DEV_PRED DEV_EDGES HIST_PRED HIST_EDGES
python extension/e11_insurance.py DEV_PRED DEV_EDGES HIST_PRED HIST_EDGES
python extension/e12_direction.py DEV_PRED DEV_EDGES HIST_PRED HIST_EDGES
~~~

Use Python with NumPy, pandas and a Parquet reader. DEV and HIST identify the development and previously examined historical tables. E10 reads the published E8 and E9 hindsight minima. E12 also uses the E11 aggregate file. Distance columns give sums of absolute differences in ticks, with $10^{10}$ ticks per percentage point.
