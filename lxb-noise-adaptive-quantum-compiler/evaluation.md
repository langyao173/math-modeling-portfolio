# How much exact simulation should a compiler buy?

Differences in two-qubit gate counts help decide how many candidate circuits to score. On 51 newly generated programs and four noise maps, 341 exact evaluations recover all 204 pool maxima. On other circuits, a fixed number of evaluations can require very different amounts of work. We study how the best allocation changes when the budget concerns calls, arithmetic operations or elapsed time.

[Generator](extension/e6_gap_transfer.py) · [Channel contraction](extension/channel_network.py) · [Selection rules](../reanalysis/shortlist.py) · [Allocation](../reanalysis/allocation_cost.py)

## 1. When is a close second worth evaluating?

The proxy is the compiler's log reliability less 0.002 per two-qubit gate and 0.0005 per layer. Rank in decreasing order, using generation order for a tie in a fixed-size list. A pool is matched when its best shortlisted success probability is within $10^{-10}$ of its maximum. Each score is the probability of an accepted measurement under the evaluator's channel model. All comparisons use the identical pool for a given circuit and map.

**Archive.** Let $d_j=\max_i s_i-s_j$ for proxy scores $s_j$. On each training suite, measure the smallest gap to a maximiser. Retain candidates with small raw gap or small gap divided by the pool standard deviation. Choosing the largest required gap on the other two suites gives [89 evaluations for 57 matches](../reanalysis/results/shortlist.csv) on the scoreable E4 inputs. Several scaling rules were explored on these data. Freezing the two limits on the whole E4 archive gives 0.00097528 and 0.01369853.

**E6, new generator seeds.** Generate all eight families at widths 6 and 7 with seeds 303, 404, 505 and 606. Remove exact circuit duplicates against public inputs and earlier draws. The [generation log](results/extension/e6_generation.csv) keeps all 64 draws. The gap rule matches 61/61 pools on the seven-qubit backend and 56/61 on the sixteen-qubit backend. Five misses motivate a rule sensitive to differences in circuit structure.

**E7, a second set of draws.** Let $u=-\log(1-\operatorname{median}p_{\rm edge})$. If two candidates within $u$ of the leading proxy have different two-qubit gate counts, evaluate the top three, including ties at the third score. Otherwise evaluate the leading ties. Use seeds 707, 808, 909 and 1010, with the public inputs and E6 also excluded from the [new roster](results/extension/e7_generation.csv). In each rotated map, cycle the values of the two-qubit and readout error tables by one position in file order. This preserves both histograms.

| Map | Candidates | Top two, matches | Structural rule, calls | Structural rule, matches |
|---|---:|---:|---:|---:|
| Small | 1,526 | 47 | 82 | 51 |
| Medium | 1,479 | 51 | 83 | 51 |
| Small, rotated | 1,499 | 50 | 100 | 51 |
| Medium, rotated | 1,481 | 50 | 76 | 51 |
| Total | 5,985 | 198 | 341 | 204 |

The fixed top three also match 204/204 with 612 calls. Four maps reuse each of the 51 programs. There is no guarantee that a pool with a large gap cannot hide a better candidate. [E6](../reanalysis/results/transfer.csv) · [E7](../reanalysis/results/structural.csv) · [Individual decisions](../reanalysis/results/structural_circuits.csv)

## 2. Score wide routing detours by local channel contraction

A circuit with a long routing detour can touch many wires without a comparable increase in interaction width. We encountered a thirteen-wire candidate in the rotated medium configuration. The new evaluator contracts the success probability directly.

For a noisy operation with Kraus matrices $K_a$, build the local transfer tensor from $\sum_a K_a\otimes\overline{K_a}$. Interleave ket and bra axes so each wire has dimension four. Initialise every input with $(1,0,0,0)$. Terminate an unobserved wire with the trace $(1,0,0,1)$. On measured outputs, contract diagonal projectors in the declared measurement order and sum over accepted bitstrings. This is density-matrix propagation in a different contraction order. No truncation or measurement sampling is used. It assumes the single terminal measurement convention of these benchmarks.

For E6 and the first three E7 configurations the original dense simulator is used. The fourth E7 configuration uses the network. [E8](extension/e8_all_pools.py) rebuilds all three E4 input suites with the current compiler and scores **all 65 inputs, 1,749 candidates**, including 229 candidates for eight inputs without complete earlier scores. This is a fresh run. Thirty of the 65 proxy sequences differ from the archive, so assigning these probabilities to old rows by position would be incorrect.

* The largest planned intermediate has 262,144 complex entries. Some candidates touch 16 wires, for which the full density matrix would have $4^{16}$ entries. These counts describe tensor dimensions. Peak process memory and elapsed time also depend on the implementation.
* One narrow candidate per input was also scored by the dense method when it used at most nine wires. For the [48 comparisons](results/extension/e8_overlap.csv), the largest absolute difference is below $10^{-14}$.
* The structural shortlist recovers 63/65 maxima. The misses are `hs4_n4` and `qec_en_n5`, at losses of 0.0000020 and 0.0050191. Combining the gap and structural rules recovers all 65 with 148 calls in this exploratory comparison. [Pools](results/extension/e8_networks.csv) · [Summary](../reanalysis/results/network.csv)

## 3. Sharing a budget across a repeated library

**E9.** Keep the 11 QASMBench inputs fixed. Shuffle error values separately over medium-device edges and readouts with NumPy generator seeds 1201–1212. The compiler regenerates each pool. The combined rule retains 122 of 132 maxima with 318 calls. A variant keeping leaders of every nearby gate-count class plus the gap rule matches 126 with 313 calls. Both can lose as much as 0.03223 in success probability. [Score table](results/extension/e9_calibrations.csv) · [Comparison](../reanalysis/results/calibration.csv)

**E10.** Use the E9 maps to estimate each circuit's mean shortfall $R_i(k)$ if the first $k$ candidates are evaluated. A separate objective estimates the fraction of times the maximum is missed. For each total allowance $B$ compute

$$
D_i(B)=\min_{1\le k\le 10}\{D_{i-1}(B-k)+R_i(k)\},\qquad D_0(0)=0.
$$

Break objective ties by the sum of squared allocations, then lexicographically. Fix the allocations and generate 24 further maps, seeds 1213–1236. Each table row below uses 22 calls per map for all 11 circuits, or 528 calls across 264 pools.

| Allocation | Misses | Mean shortfall | Worst shortfall | Estimated contraction work, billions |
|---|---:|---:|---:|---:|
| Two per input | 17 | 0.000497 | 0.04435 | 1.571 |
| Minimise misses on E9 | 18 | 0.000598 | 0.04435 | 0.879 |
| Minimise mean loss on E9 | 47 | 0.000123 | 0.01336 | 3.934 |

Mean loss and the number of exact ties measure different objectives. The mean-loss allocation spends five calls on `sat_n7` but just one on six other inputs. It cuts average loss by about 75% while requiring 2.50 times the estimated arithmetic of uniform allocation. The flop totals sum the greedy contraction planner's estimates over shortlisted candidates. They exclude planning, compilation, and memory traffic. [Allocation code](../reanalysis/allocation.py) · [Training choices](../reanalysis/results/library_allocations.csv) · [E10 outcomes](../reanalysis/results/library_summary.csv)

## 4. Reusing computation saved by simplifying the measurement

**E11.** A fixed number of calls gives expensive and cheap contractions the same price. For a prefix of length $k\le8$ on circuit $i$ let $F_i(k)$ be the sum of its estimated operation counts. Given the current map and a reference depth $r$, limit both the number of calls to $11r$ and work to $\sum_i F_i(r)$. Fit mean loss curves on the preceding 36 maps. After each circuit, retain nondominated combinations of calls, work and expected loss, with a backpointer to the chosen prefixes. Future costs are additive, so discarding a dominated state cannot improve the minimum attainable loss.

At $r=2$ on seeds 1237–1260, budgeting calls alone lowers mean loss from 0.000324 to 0.000119 and raises estimated work from 1.608 to 3.848 billion operations. With both caps it takes 1.605 billion operations and gives 0.000325 loss, with 50 misses against 18. The training loss curves cannot tell which map will need a longer list. This motivates finding savings that allow us to retain the initial choices. [Map results](results/extension/e11_cost_maps.csv) · [Two budgets](../reanalysis/results/cost_summary.csv)

**E12.** Factor the indicator of an accepted measurement into fixed bits, free bits and a residual table. An output bit is free only if flipping it preserves membership for *every* accepted string. By closure under the individual flips, the indicator is constant on each joint free-bit fibre. Preserve the full joint table on the residual bits. Tracing out a free wire is exact. A trace-preserving channel with no relevant output can then be removed by $\mathcal E^*(I)=I$, marking every input relevant whenever even one output matters.

For `sat_n7` the eight accepted strings are `0111xxx`. Removing all three trailing bits helps 696 candidates but raises the estimate on 65 others because the greedy contraction order changes. Total estimated work for 761 candidates rises from 40.958 to 68.770 billion operations if the factored network is always used. Choosing the cheaper of the two plans **from tensor shapes before evaluation** reduces this to 18.013 billion. E12 compares both plans inside the same candidate generation for all four set-valued inputs on the E11 maps. This pairing matters because independent regeneration changed some candidate scores in a preliminary run. The maximum discrepancy in accepted probability over 2,057 pairs is $3.06\times10^{-15}$ or smaller. [Implementation](extension/channel_network.py) · [Pairs](results/extension/e12_paired.csv) · [By input](../reanalysis/results/factor_profile.csv)

**E13.** Keep the first $r$ candidates of every circuit. Allow up to eight using the cheaper plan for each and reinvest the savings. Within a circuit, extend the prefix until its original work runs out. Across the library, use a Pareto frontier for work and mean loss fitted on the preceding 60 maps. The original prefixes are feasible because each planned contraction costs at most the original one. Every extended prefix contains the original choices, so exact selection cannot increase loss in any pool. The guarantee is for the work estimate and probability under the model. There is no cap on the number of calls in this experiment.

| Seeds 1261–1284, initial depth two | Calls | Work, billions | Misses in 264 | Mean loss |
|---|---:|---:|---:|---:|
| Original | 528 | 1.570 | 23 | 0.00033327 |
| Cheaper plan | 528 | 0.530 | 23 | 0.00033327 |
| Extend each separately | 729 | 1.371 | 12 | 0.00011860 |
| Share savings | 1,365 | 1.430 | 2 | 0.00000040 |

[All 5,813 candidates](results/extension/e13_frontier.csv) · [Allocation](../reanalysis/reinvest.py) · [Decisions](../reanalysis/results/reinvest_cases.csv) · [Totals](../reanalysis/results/reinvest.csv)

## 5. When the budget is time

**E14.** Price and run the plans on 12 more maps (seeds 1285–1296). The three arms run in each of the six possible orders twice, caching local channels within an arm. Time starts after the common generation and proxy sort and ends after the selected contractions. Only then do we score the full pools. At depth two the original, cheaper-plan and shared rules miss 7, 7 and 1 of 132 optima. Their median times per library are 0.380, 0.436 and 1.589 seconds. In the shared rule the median planning time alone is 1.273 seconds. Median common input preparation is 5.680 seconds. Choosing a contraction order is expensive on these small problems. [Clock measurements](results/extension/e14_time.csv) · [Inputs](results/extension/e14_circuits.csv)

**E15.** When the requested output is a circuit, evaluating a singleton list cannot change the answer. Assign zero cost to this decision. If the probability must also be reported, it still needs evaluation. For longer lists, calibrate median cumulative microseconds on a separate run of the 12 E14 maps, including contraction planning and execution with the original network, sharing local channels within a circuit. Set the total price limit to the sum of calibrated prices for depth two. We test three allocations under this limit. Each allows 1–8 candidates per input.

1. Pay for every list and minimise the mean loss curve estimated on E9–E11.
2. Skip singleton evaluations and re-optimise with the same curves.
3. Also use the observed difference between the two highest proxy scores. Average the unconditional curve and the curve on the eight closest training gaps for that circuit, with equal weights. Decide before observing any success probabilities.

For seeds 1297–1320, use one of the 24 possible execution orders per map, permuted with seed 1297. The clock includes allocation. The calibrated price limits predicted time only. All methods use the same pools and a separate post-decision scoring pass.

| Rule | Calls | Misses in 264 | Mean loss | Worst loss | Median seconds for 11 |
|---|---:|---:|---:|---:|---:|
| Two per input | 528 | 25 | 0.000436 | 0.019744 | 0.595 |
| Pay for every list | 504 | 31 | 0.000302 | 0.019744 | 0.617 |
| Skip singleton | 528 | 36 | 0.000214 | 0.019744 | 0.573 |
| Skip and condition on gap | 501 | 29 | 0.000198 | 0.018669 | 0.557 |

The conditional rule has 54.5% lower mean shortfall and four more misses than depth two. Per map, mean shortfall falls on 11, ties on seven and rises on six. One input, `sat_n7`, accounts for 84.2% of the net decrease. It receives three to five candidates and loses no probability on these maps. The rule is faster on 15 of 24 maps, with a median paired time ratio of 0.948. Median common preparation takes 6.959 seconds. The machine was running other CPU work (Windows, i9-13900HX, BLAS limited to one thread). Treat these as exploratory paired clocks, with no fixed speed guarantee.

![Estimated work and loss by circuit](../reanalysis/figures/compiler_budget.png)

The left panel uses E13. The right uses E15 and omits two circuits with zero loss in both arms. A longer list is always safe for probability at fixed pool membership. A prescribed deadline needs a different model of cost.

[Calibration](results/extension/e15_calibration.csv) · [Timed code](extension/e15_clock.py) · [Allocator](../reanalysis/clock_budget.py) · [Decisions](results/extension/e15_decisions.csv) · [Paired clocks](../reanalysis/results/timed_scores.csv) · [Totals](../reanalysis/results/timed_summary.csv)

## 6. Score eight candidates in less time than two

The E15 study allocates time assuming a particular scoring algorithm. We next changed the cost of scoring itself. In 24 fresh maps (seeds 1321–1344) the new method evaluated eight candidates per input in less time than the original method took for two on **23 maps**. It reached the best score in all 264 pools. The comparison includes shortlist allocation, contraction planning and evaluation. It excludes generating and sorting the same candidates for all methods.

![Paired times for the same eleven programs and number of missed maxima at each depth](../reanalysis/figures/fused.png)

### Absorb the channel in the gate

Use the Hilbert–Schmidt orthonormal basis $(I,X,Y,Z)/\sqrt{2}$ on each wire. Density operators and Hermiticity-preserving maps have real coefficients in this basis. For a unitary $U$ on $n$ wires, put $d=2^n$. The error model mixes the output with a uniformly chosen nonidentity Pauli conjugation with total probability $p$. Summing all $d^2$ Pauli conjugations maps $A$ to $d\operatorname{tr}(A)I$. Subtract the identity action and divide by $d^2-1$. The identity coordinate is unchanged and every traceless component is multiplied by

$$
1-\frac{4^n}{4^n-1}p .
$$

Scale those rows of the unitary transfer matrix once. Cache the matrix by gate and error probability within a single circuit's candidate list. Multiply successive one-wire maps into the next two-wire input, starting from $(1,0,0,1)/\sqrt2$. For a readout flip probability $r$ and outcome bit $b$, the final row is $(1,0,0,(-1)^b(1-2r))/\sqrt2$. This leaves binary indices at the acceptance mask. The [implementation](extension/pauli_score.py) also drops channels outside the measured past and factors the accepted strings as in E12. It assumes the Track A terminal measurement convention and the specified depolarising and independent bit-flip channels.

### A paired time comparison

For each map the eleven input programs, circuit pools, outputs and proxy ranking are identical across methods. Each of the 24 permutations of the four methods occurs once, shuffled with seed 1321. Only after all timed decisions are complete is the complete pool scored by the original channel implementation. A miss means loss greater than $10^{-10}$. Times are medians over the 24 maps for one library of eleven inputs.

| Decision rule | Calls | Misses | Mean loss | Worst loss | Seconds | Median paired time ratio |
|---|---:|---:|---:|---:|---:|---:|
| Original, first two | 528 | 23 | 0.000344 | 0.025836 | 0.500 | 1.000 |
| E15 conditional allocation | 460 | 40 | 0.000159 | 0.009953 | 0.478 | 0.986 |
| Fused, first two | 528 | 23 | 0.000344 | 0.025836 | 0.073 | 0.151 |
| Fused, first eight | 2,112 | 0 | 0 | 0 | 0.295 | 0.593 |

The largest absolute score difference against the original contraction among the first eight was $3.61\times10^{-14}$ or less. The speed gain at depth two buys a larger search. Of the 264 pools, 189 first reach the maximum at rank one and 52 more at rank two. Four require rank five or six. The depth-six observation is retrospective. The timed policy always scores eight.

Common candidate preparation has a median of 5.277 seconds. Including that cost, medians for the original two and fused eight are 5.766 and 5.552 seconds, and the median paired reduction is **3.08%**. The scores concern a simulated success event. The times are measurements on one local machine with other workloads running. There were no quantum processor calls.

[E16 experiment](extension/e16_fused.py) · [Timings](results/extension/e16_timings.csv) · [Decisions](results/extension/e16_decisions.csv) · [All 5,724 candidates](results/extension/e16_pools.csv) · [Summary](results/extension/e16_summary.csv)

### What does wire fusion contribute?

A separate [ablation](extension/e17_fusion.py) uses the 12 earlier timing-calibration maps and fixes the same two candidates per program. All six execution orders occur twice. Moving from the original calculation to real coordinates with absorbed noise, simplified outputs and explicit gate tensors changes the median from 0.450 to 0.103 seconds. Fusing the one-wire segments reduces it further to 0.071 seconds. This last comparison changes only the fusion step. It is faster on 11 of 12 maps, with a median paired ratio of 0.681. Maximum score discrepancy is below $3.59\times10^{-14}$. [All 36 timings](results/extension/e17_ablation.csv).

## Commands and scope

The tests concern classical simulation of the competition channels. The perturbations are synthetic relabellings of a single calibration. The final stages ask about recurring programs on altered maps. They provide no evidence of performance on unseen devices. Exact candidate scoring uses the benchmark's acceptance predicate. The timing experiments measure a library selection stage, with no comparison against the full contest deadline. Re-running E15 fits prices to the new machine and can change decisions.

From this project, install the existing package and the extensions in an isolated environment. The study used Cirq 1.6.1, NumPy 2.4.6, pandas 2.3.3, opt_einsum 3.4.0 and ply 3.11. Use a fresh suite path because the original builder replaces generated suites there. Set `PYTHONHASHSEED=0` before starting Python, for example `export PYTHONHASHSEED=0` in a POSIX shell or `$env:PYTHONHASHSEED='0'` in PowerShell. The project includes the QASMBench inputs and [license](extension/LICENSE_QASMBench).

```sh
python -m pip install -e . cirq==1.6.1 numpy==2.4.6 pandas==2.3.3 opt_einsum==3.4.0 ply==3.11
python extension/build_suites.py . extension/qasmbench ../generated_suites
python extension/e6_gap_transfer.py
python extension/e6_gap_transfer.py e7
python extension/e8_all_pools.py ../generated_suites
python extension/e9_calibrations.py ../generated_suites
python extension/e9_calibrations.py ../generated_suites test
python extension/e9_calibrations.py ../generated_suites cost
python extension/e9_calibrations.py ../generated_suites factor
python extension/e9_calibrations.py ../generated_suites frontier
python extension/e14_library.py ../generated_suites
python extension/e15_clock.py ../generated_suites
python extension/e16_fused.py ../generated_suites
python extension/e17_fusion.py ../generated_suites
```

The following shorter path starts from the checked-in score tables. Run it at the portfolio root with NumPy and pandas.

```sh
python reanalysis/shortlist.py
python reanalysis/allocation.py
python reanalysis/allocation_cost.py
python reanalysis/reinvest.py
python reanalysis/clock_budget.py
```
