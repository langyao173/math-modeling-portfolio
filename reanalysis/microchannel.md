# What can six printed decimals identify?

[Microchannel design](../apmcm2026-b-chip-microchannel/README.md) · [84 data rows](../apmcm2026-b-chip-microchannel/data/attachment2.tsv) · [Exact certificates](results/chip_rounding.json) · [All 891 decisions](results/chip_decision.csv)

Can one cubic surface pass through all 84 rounding intervals if every response is recorded to six decimal places? Such a surface exists for thermal resistance. It cannot exist for pressure drop or temperature nonuniformity. Over every admissible thermal surface the original recommendation retains maximum coverage, with width ratios 0.2225 and 0.2200 tied. This conclusion concerns the 891 archived candidates. No new fluid simulations enter the calculation.

## 1. A test of compatibility

The earlier extension used a least-squares fit and attributed its small residual to a cubic data generator. Least squares minimises the sum of squared errors. The rounding question requires a uniform bound. Even a successful uniform fit cannot identify the generator.

Let $y$ be the published values multiplied by one million. We interpret shorter decimals as having trailing zeros. The assumed observation interval is closed and has radius $1/2$ in these units. This models printing precision only. No CFD discretisation or physical measurement error has been estimated.

Write $X_d$ for the monomials of total degree at most $d$ in $(100\beta-15, 2\gamma-7, N-4)$. This invertible change of units keeps the sample design integral. The quadratic and cubic models contain 10 and 20 terms. For each of the three responses compute

$$
\delta_d=\min_b \Vert X_d b-y\Vert_\infty.
$$

| Response | Best quadratic error | Best cubic error | Cubic fits all 84 rounding intervals |
|---|---:|---:|---|
| Thermal resistance | 8,948.284881 | 0.405458 | Yes |
| Pressure drop | 6,795.625000 | 1,575.312500 | No |
| Temperature non-uniformity | 16,653.905418 | 718.914329 | No |

Errors in the table are in millionths of the dimensionless response. Ordinary least squares for thermal resistance misses one or more intervals with a maximum error of 0.518660. The minimax error is exactly $24071049/59367526$ millionths. For each cell the supplied coefficients give the stated error and a signed weight vector $w$ satisfies

$$
X_d^\top w=0,\qquad \Vert w\Vert_1=1,\qquad w^\top y=\delta_d .
$$

For any other coefficients $b'$, the absolute weighted residual is bounded above by the largest absolute residual. The weight vector therefore proves a matching lower bound. The solver locates tight inequalities. Rational arithmetic checks the equalities and all 84 inequalities after the solve.

## 2. A sharp range at the recommended geometry

Set $q$ to the cubic basis at $(0.22,4.5,4)$. Minimise and maximise $q^\top b$ over the same 84 rounding intervals. For any $w$ with $X_3^\top w=q$, the value lies between $w^\top y-\Vert w\Vert_1/2$ and $w^\top y+\Vert w\Vert_1/2$. Separate weight vectors and feasible surfaces attain the two endpoints.

| Quantity | Dimensionless thermal resistance |
|---|---:|
| Lowest compatible cubic | 0.741182772102 |
| Highest compatible cubic | 0.741183759563 |
| Competition cubic least-squares prediction | 0.741183212982 |
| Competition Gaussian process prediction | 0.741295228876 |

The last two predictions come from the [archived comparison](../apmcm2026-b-chip-microchannel/competition_code/%E4%BB%A3%E7%A0%81/dual_proxy_check.csv). A prediction can fall inside the interval even when the fitted surface violates an interval elsewhere. The Gaussian process belongs to a different model class. A new CFD evaluation would be needed to compare the two predictions against an observed response.

There is also a simple counterexample to unconditional identification. Add any multiple of

$$
\beta(\beta-0.10)(\beta-0.15)(\beta-0.20)(\beta-0.30)
$$

to a compatible cubic. This fifth-degree term vanishes at all 84 observed geometries and changes the prediction at $\beta=0.22$. The sharp interval therefore depends on the model restriction. It is not a confidence interval.

## 3. Does the recommendation depend on that choice?

Freeze the [891 candidates from the archived rerun](../apmcm2026-b-chip-microchannel/competition_code/%E4%BB%A3%E7%A0%81/p3_pareto_front.csv), their pressure drops and their temperature scores. This archive differs in size from the 884 candidates reported for the original run. We use the [competition coverage rule](../apmcm2026-b-chip-microchannel/competition_code/%E4%BB%A3%E7%A0%81/p4_weight_robust.py), with a separate min–max normalisation of each response over the frozen list. For each of the 2,556 weight triples in hundredths summing to one with each weight at least 0.10, a design counts if its weighted score is within 0.05 of the lowest score. The criterion maximises the number of such weights. It differs from minimising the largest regret.

| Zero-based row | Width ratio | Depth ratio | Pin rows | Original coverage count | Count over all compatible cubics |
|---|---:|---:|---:|---:|---:|
| 311 | 0.2200 | 4.5 | 4 | 2,407 | 2,406 |
| 312 | 0.2225 | 4.5 | 4 | 2,406 | 2,406 |
| 779 | 0.224680 | ≈4.5 | 4 | 2,404 | 2,405 |
| 310 | 0.2175 | 4.5 | 4 | 2,405 | 2,402–2,404 |

The first two designs tie for every compatible cubic. No other candidate can cover more than 2,405 weights. A first-occurrence tie break still returns the original row 311. The two measures of stability differ. The selected row is unchanged, while uniqueness is lost.

**How the bounds are obtained.** Let $L=(X_3^\top X_3)^{-1}X_3^\top$ and $a_i^\top=q_i^\top L$. The exact relation $LX_3=I$ implies $R_i=a_i^\top(y+e)$ for a single vector of rounding errors with $|e_j|\le 1/2$. Thus $a_i^\top y\pm\Vert a_i\Vert_1/2$ encloses each prediction. These simultaneous outer bounds already fix the minimum and maximum thermal rows. We propagate the bounds through normalisation, rounding every lower score down and every upper score up. The count of weights known to be covered and the count still possible bound every design's result.

Only two unresolved comparisons can affect first place. Both involve row 527 at weights $(0.64,0.23,0.13)$. Write $P_i,T_i$ for the two fixed normalised responses. Multiplying the difference from the allowed regret by the positive factor $100(R_{\max}-R_{\min})$ gives

$$
64(R_i-R_{527})+
\left[23(P_i-P_{527})+13(T_i-T_{527})-5\right] (R_{\max}-R_{\min}).
$$

Substitute the shared error vector once for this entire expression. Its upper bounds are strictly negative for both rows, as recorded in the [two rational comparisons](results/chip_contrasts.csv). Each row therefore covers that weight. Other intervals in the table may be conservative. This calculation does not regenerate the Pareto set, perturb the other two response models or establish an optimum over continuous designs.

## What happens between the 2,556 preference vectors?

Restrict every weight to at least 0.10 and integrate over all such preferences using ordinary area. This is a specific decision rule. The finite grid gives positive mass to its boundary points, while the continuous triangle gives them zero mass. Both use the same regret allowance of 0.05. For normalised response vector $z_i$, the region accepting design $i$ is the intersection

$$
A_i=\left\{w:\mathbf{1}^\top w=1,\ w\ge0.10,\quad w^\top(z_i-z_j)\le0.05\ \text{for every }j\right\}.
$$

Substitute $w_\phi=1-w_R-w_P$ and clip the triangle by one half-plane per rival. Divide the resulting polygon area by $0.7^2/2$. For a pair of cubic projections $l_i,l_j$ the thermal contrast has centre $(l_i-l_j)^\top y$ and radius at most $\lVert l_i-l_j\rVert_1/2$ in last-digit units. Bound the positive normalisation range with the same argument. This shared-error bound tightens the candidates whose outer area can reach the largest inner area in the initial calculation.

Rounding every difference upward to an integer multiple of $10^{-10}$ gives a sufficient inequality for every nonnegative weight. Rounding down gives a necessary one. The code computes all intersections with integer homogeneous coordinates and compares rational areas exactly. Individual inner and outer polygons can be conservative. A strict separation nevertheless proves a unique maximiser.

| Design on the archived list | Width | Original predictions, area (%) | Compatible cubic, enclosing area range (%) |
|---|---:|---:|---:|
| 311 | 0.220000 | 94.59816 | 94.55031–94.55807 |
| 312 | 0.222500 | 94.59139 | 94.57505–94.58279 |
| 779 | 0.224680 | 94.53810 | 94.55308–94.56090 |

The lower area for 312 exceeds the largest upper area of any rival, belonging to 779, by more than **0.014 percentage points**. The winner has depth ratio 4.5 and four pin rows. The result concerns the continuous distribution of weights. The design list is still discrete, and the pressure and uniformity columns are unchanged. There is no new CFD observation.

![Preference polygon and the area comparison across four leading widths](figures/chip_area.png)

[Integer clipping and area calculation](chip_area.py) · [All 891 bounds](results/chip_area.csv) · [Exact fractions and vertices](results/chip_polygons.json)

## Reproduce

From the repository root, Python 3.13 with NumPy and pandas suffices to verify all eight rational certificates and repeat the preference calculation. Run `python reanalysis/verify.py`. To build the certificates, decision tables and area polygons from the raw table, use

```sh
python -m pip install scipy sympy
python reanalysis/chip_rounding.py
python reanalysis/chip_decision.py
python reanalysis/chip_area.py
```

The JSON stores coefficients in increasing total degree and then lexicographic order of variable-index combinations with repetition. Weight keys use one-based row numbers from the input table. The decision CSV uses zero-based candidate indices to match the archived program. The LP solutions can have different valid certificates on different solver versions. Exact checks depend on feasibility and matching bounds.
