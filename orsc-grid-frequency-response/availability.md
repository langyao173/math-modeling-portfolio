# When does a storage controller have to be available?

An action affects the frequency reading two minutes later. Forecasting beyond the clock hour is useful even when the action itself lasts one minute. In the same 50,166 simulated hours used by the [earlier controller](README.md#which-disturbance-will-still-need-correction-in-two-minutes), the new policy reduces violations from **4,780 to 3,127 minutes** and absolute input from 196,220 to 158,581 at the reference gain. It needs no hourly optimisation of a planned input sequence.

[Controller](extension/tail_control.py) · [Historical choices](results/extension/tail_selection.csv) · [All periods](results/extension/tail_periods.csv) · [Minute of hour](results/extension/tail_clock.csv) · [Totals](results/extension/tail_summary.csv)

## E12. A forecast across the hour

The disturbance $x_t$ is a recorded time series. The simulated observation is $y_t=x_t+I_t$, with $I_{t+1}=a I_t+g_t u_{t-1}$. The controller observes $y_t$ and its own commands. The simulator alone sees $x_t$ and the physical gain $g_t$. Keep the threshold $\theta$ at the training 99.5th percentile of $|x|$ and the original limits on storage, power, ramp and effort. Each complete hour has 61 readings and contributes 60 outcomes. The state carries across adjacent hours. A gap resets the simulation.

Fit separate regressions at each minute of the hour. Each training window has twelve readings ending at the decision time and eight future readings. Estimate a mean vector for each hour of day and weekday/weekend group, shrinking it towards the minute-specific mean with 30 pseudo-observations. Estimate a common slope matrix within each minute on the centred vectors. Retain the residual distribution separately by minute and horizon. The first lead is used to learn the response. The action uses leads 2 through $H+1$, with $H$ selected from 2, 3 and 4. After a reset, collect twelve readings before applying the tail rule.

For an estimated response $b$, subtract $b$ times the unit response to past commands before using the regressions. Restore the forecast effect of those commands, including the one still in the queue. Tilt the forecast downwards by $\xi\theta s/10.5$, where $s$ is stored energy relative to the midpoint. This small shift favours discharge when energy is abundant. Write $f_j$ for the result at lead $j+1$ before the new action.

### The value of an input

At proposed centre $z$ the empirical slope of mean excursion outside the band is

$$
D_j(z)=\Pr(z+\epsilon_j>\theta)-\Pr(z+\epsilon_j<-\theta).
$$

Opposite tails cancel. At a symmetric forecast with large uncertainty the sign of the correction can matter more than the width of the interval. Tabulate the slope at 801 equally spaced centres from $-2\theta$ to $2\theta$. Interpolate linearly, hold the endpoints constant beyond the grid, and let $\Phi_j$ be an antiderivative. Monotonicity makes $\Phi_j$ convex. With later commands set to zero in this calculation, minimise

$$
\frac1b\sum_{j=1}^H\Phi_j(f_j+b a^{j-1}u)
+\lambda |u-u_0|+\frac{(u-u_0)^2}{2c}.
$$

The restoring input is $u_0=\gamma s$. The price $\lambda$ is the selected penalty times the square of the unfilled fraction of effort credit. If $D$ is the derivative of the first term, the unconstrained optimum solves $u=u_0-c\,\mathrm{sign}(D(u))(|D(u)|-\lambda)_+$. The right side is nonincreasing. Ten bisections on the power and ramp interval leave an uncertainty of at most $0.7/1024$ input units. Project onto the tighter storage and effort interval. Its braking reserve funds every step needed to reach zero. The forecast and command are recomputed next minute.

## E13. Learning the response from earlier commands

Let $h_{t+1}=a h_t+u_{t-1}$. When the gain is constant, $I_t=g h_t$. Apply the fitted one-step forecast to the observed history and subtract it from the next observation to get $r_t$. Apply the same linear slopes to the unit response history, omitting the intercept, to get the corresponding residual $d_t$. Then $r_t=g d_t+\epsilon_t$. Use the gain minimising

$$
F_t(b)=32(b-14)^2+\sum_{i\le t}\rho^{t-i}(r_i-bd_i)^2,\qquad 7\le b\le28.
$$

The fit is updated only after the corresponding observation arrives. The main rule uses $\rho=1$. A sensitivity run uses a seven-day half-life in contiguous minutes. The data-dependent residuals need not be independent. This regression may absorb model error and has no claim to structural identification.

**A pathwise guarantee.** Write $A_{t-1}$ for the quadratic coefficient of $F_{t-1}$, $\hat b$ for its constrained minimiser, and $\ell_t=(r_t-\hat b d_t)^2$. Since $F_{t-1}(b)\ge\min F_{t-1}+A_{t-1}(b-\hat b)^2$, completing the square gives

$$
\min F_t\ge\rho\min F_{t-1}
+\ell_t\frac{\rho A_{t-1}}{\rho A_{t-1}+d_t^2}.
$$

The unused $(1-\rho)32(b-14)^2$ is nonnegative. Summation bounds the discounted online loss above the best penalised constant on the same realised regressors by the discounted sum of $\ell_t d_t^2/(\rho A_{t-1}+d_t^2)$. At the end of each contiguous stretch the code records both sides. The bound concerns forecast residuals. It cannot certify a violation count on a different control trajectory.

## E14. Which part of the hour matters?

![Clock-minute counts and sweep of the permitted half-hour](../reanalysis/figures/dispatch_clock.png)

The [selection program](extension/tail_experiment.py) evaluates 162 settings at gains 7, 14 and 28 in the preceding 60-day window of each record and origin. Training uses 335 days before that window. Minimise the largest violation count over gains, then the total count, effort and grid index. Refit the regressions on the first 365 days of the 395-day pre-test history. The next 90 days supply the test. No window straddles a split. The four test blocks per record are disjoint. The comparisons use existing competition histories, including periods previously examined in designing the method.

| Controller at 4.5 units per hour | Gain 7 | Gain 14 | Gain 28 | Effort at 14, thousands |
|---|---:|---:|---:|---:|
| Earlier queued-input and innovation rule | 7,539 | 4,780 | 3,013 | 196.22 |
| New rule, two-minute lead alone | 7,222 | 4,774 | 2,886 | 89.87 |
| Remove hour of day and weekend grouping | 6,236 | 4,029 | 3,226 | 168.98 |
| Forecast only readings before the next hour | 8,376 | 6,517 | 5,036 | 95.89 |
| No effort price, hard budget retained | 6,378 | 3,542 | 2,276 | 167.01 |
| No storage tilt | 5,695 | 3,183 | 2,055 | 160.61 |
| Fixed estimate of 14 | 5,704 | 3,144 | 2,497 | 158.55 |
| Full rule | **5,659** | **3,127** | **1,999** | 158.58 |

All new variants retain the full rule's setting in each block except for the change named. Suppressing predictions across the hour leaves the restoring term and physical projection active. With the full rule at gain 14 the first five minutes of each clock hour contribute 941 violations, down from 4,529 without cross-hour forecasts. The other 55 minutes contribute 2,186, up from 1,988. Minutes 56 through 59 absorb 36.5% of all input. The controlled path avoids 10,109 of the 13,038 uncontrolled violations and introduces 198 others.

Relative to the earlier rule, 22 of 24 blocks improve at gain 14. All twelve budget-by-gain totals improve in violation minutes. At the smallest budget, 1.5, total area outside the band rises at gains 7 and 14. These records overlap geographically and the budget comparisons reuse them.

Under an additional stress, the response alternates weekly between gains 7 and 28. Reversing the starting phase gives a second schedule. Using a fixed estimate, the full update and a seven-day half-life gives respectively 4,202, 4,170 and 4,151 violations starting at 7, and 3,980, 3,863 and 3,853 starting at 28. A single fitted gain then approximates a mixture of past responses.

## E15. Give the controller only half the hour

Constrain nonzero commands to a repeating 30-minute window. The storage state, queued response and effort account continue through the other half. If $k$ active minutes remain, including the present one, limit the action magnitude to $0.35k$ to allow a ramp back to zero. Credit continues to arrive at 4.5 units per hour and at most nine units can be banked. Test all 60 starts in the earlier window with the same rule for breaking ties.

| Gain | Start at minute 00, observed | Start at 00, lower bound for any controller | Start chosen on history, observed |
|---:|---:|---:|---:|
| 7 | 9,713 | 7,163 | 6,405 |
| 14 | 8,375 | 5,473 | 4,399 |
| 28 | 7,222 | 3,947 | 3,497 |

**The controller with more useful timing beats a lower bound for every controller starting at the hour**, even one with access to future disturbances. The windows have equal length and receive the same credit. They need not spend it equally. At gain 14, starting at 00 spends 69,752 effort units and choosing the start spends 129,774. The best single common start in hindsight is minute 45 with 4,386 violations. The historical rule uses different starts across blocks. In both German records and the French record it beats the earlier all-hour controller. In the other three it has more violations.

### A timing bound independent of the forecast

Let $m$ be the command minute relative to the start, reduced modulo 60. Power, availability and ramp imply

$$
|u_m|\le p_m=\max(0,\min(1,0.35(m+1),0.35(30-m))).
$$

For a reading at minute $t$, the response uses commands $u_{t-2-j}$ with weights $g a^j$. Write $S_k$ for the sum of the first $k$ magnitudes in this order. With $B=4.5$, the credit account bounds $S_k$ by $2B+(k-1)B/60$. An upper bound on all prefix sums is therefore $M_0=0$ and

$$
M_{j+1}=\min\{M_j+p_{t-2-j},\ 2B+jB/60\}.
$$

Summation by parts with nonincreasing weights gives
$$
|I_t|\le g\left[\sum_{j=0}^{179}a^j(M_{j+1}-M_j)+\frac{a^{180}}{1-a}\right].
$$

The tail allows unit input forever. A gap can only remove terms. If the uncontrolled magnitude exceeds $\theta$ plus this bound, no admissible input history can save that reading. The count uses a $10^{-8}$ margin. It relaxes storage and simultaneous feasibility, so the bound need not be attainable. With unlimited effort, replace the bracket by $\sum_{j=0}^{59} a^j p_{t-2-j}/(1-a^{60})$. At gain 14 the corresponding floor for the 00 start is **5,201**, still above 4,399.

[Half-hour experiment and bounds](extension/duty.py) · [Selection scores](results/extension/tail_duty_training.csv) · [Chosen starts](results/extension/tail_duty_choice.csv) · [Test sweep](results/extension/tail_duty_test.csv)

### Run from this directory

Use the existing Python environment for the grid project. The runs used Python 3.13.5, NumPy 2.3.2, pandas 2.3.1 and Numba 0.65.0. The selected minute series in `data/selected` ([six sources](extension/sources.csv)) and [split dates](results/extension/chronology.csv) are already included. Use one BLAS thread for the small regression systems. The scripts run six control simulations at a time.

~~~sh
python extension/tail_experiment.py
python extension/duty.py
~~~

The first program writes [all calibration scores](results/extension/tail_calibration.csv), selections, daily results, period results, clock profiles and totals. In a clock profile, effort is indexed by command minute and violations by outcome minute. A listed zero gain regret for the fixed arm means that the learner was off. The second program uses the chosen settings, evaluates all starts at gain 14 and compares the hour and historical starts at the other gains. All results are for the stated storage simulator.
