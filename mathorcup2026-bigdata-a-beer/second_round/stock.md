# How many different assays must a laboratory keep?

[Review problem](README.md) · [Three-test orders](results/extension/stock/orders.csv) · [Inventory frontier](results/extension/stock/frontier.csv) · [Responses to one loss](results/extension/stock/paths.csv) · [Actual review decisions](results/extension/stock/batches.csv)

A laboratory has 23 routine measurements, 47 optional assays and at most three requests per beer. It can stop after seeing one or two results. Is it possible to fix one assay order for the entire batch while leaving the laboratory free to decide which beer to test next?

In a fitted **binary Gaussian experiment**, a single order attains the information maximum at all three stopping depths in 23 of 30 fits (20 of 27 distinct training sets). The remaining fits admit orders retaining at least 97.23% of the maximum at every depth. This measures separation of conditional distributions. The separate review experiment below measures actual detections under the recorded sensory labels.

![Worst information after one initial kit loss and the six most consequential losses](../../reanalysis/figures/assay_stock.png)

## A spare or a wider catalogue?

Before learning which of the 30 models will apply, stock a set of assay types. After the model is revealed and any damage is known, choose three in order. Every beer follows this same order as far as needed. Each unit is one batch-capable kit. One loss disables one kit before testing. No kit is consumed by a single request in this model. All kit types count equally, since purchase prices are unknown.

| Assay types without losses | Optimal worst information | Units under one loss giving this same optimum |
|---:|---:|---:|
| 3 | 74.3403% | 6–7 |
| 4 | 81.4602% | 8–9 |
| 5 | 85.6944% | 10–11 |
| 6 | 86.7115% | 12–13 |
| 7 | 92.1735% | 14–15 |
| 8 | 92.5726% | 16–17 |
| 9 | 97.2333% | 18 or more |

For each row, **two kits of each chosen type are optimal** when one can fail. Partial duplication cannot improve the value even with the odd extra unit. This is a property of these fits. It follows from the finite inventory search, with no assumption that duplication must be optimal.

- With six units, stock two each of cis-3-hexenol (53), E,E-2,4-decadienal (138) and eugenol (145). This gives 74.3403% after any one loss. If the **order** must also be fixed before the fit is revealed, even an intact full inventory permits only 51.7825% across all fits.
- With one copy of **all 47 types**, the loss of eugenol caps the guarantee at 39.2118%. Just four distinct types attain this same outage limit. Add gamma-nonalactone (146) to the three above. These four have no missing entries in the workbook and also attain the best intact four-type value.
- At five units the best guarantee is 52.1801%. One attaining stock uses fields 20, 51, 53 and 145 with a spare for 145. Restricting stock to fields with no recorded blanks caps the ratio at 89.4628%, attained by seven types. See [chemical names](results/extension/stock/fields.csv) and [individual losses](results/extension/stock/outages.csv).

## A criterion valid at any stopping depth

Collapse the five sensory flags into one binary indicator $H$. Each of the 30 training sets provides an empirical Gaussian rank transform, a mean for each class shrunk by the factor $n_g/(n_g+20)$, and one shared covariance halfway between the sample covariance and the identity. Fit the same model as in [the acquisition study](extension/acquire.py) with only the maximum of the five descriptors supplied. Denote the routine and optional blocks by $R$ and $E$. Write $\Delta$ for the difference of fitted class means and $C$ for their common covariance. After conditioning on routine measurements the optional fields have covariance $S$ and mean difference $d$,

$$
S=C_{EE}-C_{ER} C_{RR}^{-1} C_{RE},\qquad
d=\Delta_E-C_{ER}C_{RR}^{-1}\Delta_R .
$$

Neither depends on a particular beer's routine readings. Subtract the conditional mean under $H=0$. An observed subset $A$ then has distribution $N(Hd_A,S_{AA})$. Measure information by squared Mahalanobis separation

$$
I(A)=d_A^\top S_{AA}^{-1}d_A,\qquad
M_r=\max_{|A|=r} I(A).
$$

Both directional Gaussian Kullback–Leibler divergences equal $I/2$. For an ordering $\pi$ of three distinct fields, let $A_r$ contain its first $r$ fields. The criterion is

$$
\rho(\pi)=\min_{r=1,2,3} I(A_r)/M_r.
$$

The denominator always uses all 47 optional assays, even in an outage. In original repeat 2, fold 0 (both zero-based), greedy selection starts with ethyl nicotinate and retains only 92.5726% in its weakest prefix. Starting with gamma-nonalactone gives up 0.59% at the first step but permits both later maxima, for 99.4087% overall.

### Why the ratio gives an operational guarantee

Fix a fit, assume all requested results return, and allow one request at a time on a given beer. **The first $r$ answers of the chosen order suffice to simulate any adaptive choice of $r$ assays in an experiment with conditional mean contrast scaled by $\sqrt{\rho}$, for every $r\le3$.** The simulator need not know when testing will stop. Both experiments keep the routine measurements and residual covariance unchanged.

To see this, regress each new observation on its predecessors under the null. Its innovation has conditional variance $v$ and mean $H\delta$. Multiply by $\delta/v$ to obtain a normal increment with mean $H\delta^2/v$ and variance $\delta^2/v$. Block elimination shows $\delta^2/v=I(A\cup\{j\})-I(A)$. With zero contrast the innovation can be drawn independently.

The chosen sequence therefore reveals a Brownian motion with drift $H$ at successive times $I(A_r)$. To simulate the next adaptive request, its time is determined by the previous simulated answers and the requested field. The scaled experiment needs time at most $\rho M_r\le I(A_r)$. Reveal the next actual answer, then sample the requested point between the adjacent known times. Conditional on both endpoints, linear interpolation plus a centred Gaussian bridge has a distribution independent of the drift. Use the previously sampled bridge points as endpoints too. Convert the increment back into the simulated innovation. This implements the requested experiment successively without consulting later answers.

The factor is sharp. At a binding depth, the best fixed subset in an experiment scaled more strongly would have strictly greater separation. A test with equal class probabilities then has lower optimal error $\Phi(-\sqrt I/2)$ than the chosen prefix can attain. Randomisation of that prefix cannot lower its optimal error.

The argument concerns a common-covariance binary model with cost per measurement. Multiple classes with different contrasts, assay-specific prices, nonreturns and compulsory same-assay rounds fall outside the theorem. No proportional guarantee on top-ten detections follows from a proportional information bound.

## Computing the inventory frontier

The [order calculation](extension/stock.py) evaluates all 16,215 unordered triples and six orderings each. Each model assigns a triple its largest prefix ratio. The [inventory search](extension/stock_frontier.py) sorts the resulting floating-point breakpoints. At a proposed threshold every fit needs one qualifying triple contained in stock. Branch on an uncovered fit and complete one of its qualifying triples. A branch requiring a superset of an already failed addition cannot help. Binary search over the breakpoints gives the intact frontier.

Under one loss, a fit fails precisely when some unprotected type is common to every qualifying triple currently present. For such a type any feasible extension must add a spare or complete a qualifying triple excluding that type. The search tries both. Types indispensable even with all others present require two copies from the start. We test the next representable threshold above each intact value at the corresponding odd budget. Four- and five-unit stocks can be handled directly by enumerating all four-type sets and protecting the most damaging loss, comparing with the ceiling for no spares. All combinatorial comparisons use the computed double-precision ratios.

The [saved conditional laws](results/extension/stock/laws.npz) store $d$, $S$ and field indices in order of the [fit table](results/extension/stock/orders.csv). The [switch table](results/extension/stock/paths.csv) gives an attaining order for each model and relevant failure. A loss code of −1 denotes the intact stock. Losing one of two copies leaves the same types available.

## Does the order help in the review queue?

For this test we **refit within each training set**. The common inventory comparison above uses all fits and would be inappropriate as an independent validation. The local rule uses the best order of the current binary fit. The robust rule first chooses a triple maximising worst prefix coverage on the training set and five further training subsets omitting whole groups of styles. The order for that triple uses the current full training fit. The six scenarios share data.

Use the earlier descriptor-specific model for item priorities and posterior updates. Each batch of 50 has 25 requests and ten reviews. All conditions use the same one-step objective. A shared plate sends five requests for one assay by maximising the sum of the individual gains. A mixed plate sends the best five distinct beers. The single-request version updates all priorities immediately. An unreturned measurement still consumes its place.

| Timing | Fields available | Original splits | Whole styles |
|---|---|---:|---:|
| Sequential | Unrestricted | 20.67 | 16.67 |
| Sequential | Local order | 19.33 | 14.33 |
| Sequential | Robust triple | 20.33 | 15.00 |
| Five mixed plates | Unrestricted | 20.33 | 15.00 |
| Five mixed plates | Robust triple | 19.00 | 15.00 |
| Five shared plates | Unrestricted | 20.33 | 14.67 |
| Five shared plates | Local order | 19.00 | 13.67 |
| Five shared plates | Robust triple | 19.67 | 15.00 |

Entries are mean flag counts over 50 reviews of 250 beers, repeated on the original three partitions of each type. Sharing an assay across a plate changes the comparison. The robust triple gives up 1.67 detections on the sequential whole-style comparison and gains 0.33 on the shared-plate comparison. The [complete results](results/extension/stock/summary.csv) include the binary model as a separate scoring rule. [Repetition totals](results/extension/stock/totals.csv), [request paths](results/extension/stock/actions.csv.gz), [training menus](results/extension/stock/training_menus.csv) and [the exploratory 47-field screen](results/extension/stock/screen_totals.csv) explain the calculations.

The new programs use [public chemistry measurements](../data/external/ATTRIBUTION.md) and the [public sensory records with their mapping](data/public/PUBLIC_DATA_PROVENANCE.json). They run from this folder without the contest attachments. Use NumPy, pandas, SciPy, scikit-learn and openpyxl.

~~~bash
python extension/stock_frontier.py
python extension/stock_review.py
~~~
