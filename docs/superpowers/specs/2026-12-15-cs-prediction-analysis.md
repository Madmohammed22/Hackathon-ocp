# Predicting Cs from the rock profile: data analysis and design

Date: 2026-12-15. Status: draft for team review.
Sources: `dataset_Axe_01_.xlsx`, `dataset_Axe_02_.xlsx`, the OCP brief, the EDA notebook, `Contexte_IA_Rock_Profile.md` (called "the context" below), `OCP_Rock_Profile_Techniques_Recommandees.md`.
Scope: pulp chemistry → Cs. The blend optimizer is a separate project that will use this model.

## 1. Summary

- The target is monthly, so there are few examples: **111 client-months** on Axis 02 and **47 months** on Axis 01.
- **Recommended main model: Ridge regression** on monthly median chemistry with a client effect. Main challenger: an aggregate-output Gaussian process (GP).
- **Chemistry helps in one period only.** July 2024 – Dec 2025: MAE 0.052, against 0.065 for the brief's reference and 0.067 for the client mean. July 2023 – June 2024: Ridge equals the client mean (0.033), meaning it found no usable signal.
- The last known Cs is more accurate than every chemistry model in the recent period (0.025) and slightly more accurate in the earlier one (0.031).
- **All of the gain comes from April 2025 onward**, after client 1's Cs jumped in February 2025. Quarter by quarter, Ridge equals the client mean until then. Part of the gain may be the model following that jump through slowly drifting elements.
- **The date alone does almost as well.** The same Ridge given only the date scores 0.0547 in period B, against 0.0521 with the 13 elements and 0.0667 for the client mean. Predicted month-to-month changes do not track the actual ones (Spearman 0.01, 51 changes). Ranking pulps is not validated.
- The honest status today is **"promising, not yet confirmed"**.

### Working rules taken from the context

| Rule | Effect on this design |
|---|---|
| Match chemistry and Cs by calendar month, no lag search | No delays and no mixing memory in the models |
| Keep anonymized names, no selection from chemistry knowledge | Identities below are hypotheses and never drive a choice |
| Do not remove extremes automatically | Extremes are flagged; medians limit their influence |
| Analyse clients individually before sharing | Pooled and client-by-client Ridge are both reported |
| Same months and folds for every comparison | All tables below use identical rows |
| Feature selection inside the training months only | Forward selection is redone before each period |
| Cs is to be minimized; associations are not causes | Wording used throughout |

The techniques note suggests a residence-time model. The context rules out lag search for now, so it is listed as a question for the team (section 11).

## 2. The data

| Sheet | Content | Rows | Use |
|---|---|---|---|
| Axe 01 `Sortie Mining_Pulpe` | Pulp chemistry, 28 variables, 2021-01 → 2026-06 | 2,040 | Axis 01 input |
| Axe 01 `Sheet_01` | 12 variables, 2022 → 2026-01 | 1,479 | **Drop:** its 10 directly comparable variables equal the sheet above |
| Axe 01 `KPIs client` | Monthly Cs, 8 clients; no 2025 | ~650 | Axis 01 target |
| Axe 02 `SortieMining_Client01/02/03` | Chemistry per train, 14 / 14 / 20 variables | 2,388 / 2,442 / 1,170 | Axis 02 input |
| Axe 02 `CS Spec_Clients` | Monthly Cs, 3 clients, 2020 → 2026 | ~248 | Axis 02 target |

Usable months before 2026: client 1 = 44, client 2 = 43, client 3 = 24.

### Likely element identities (to confirm with OCP)

| Column | Likely meaning | Evidence |
|---|---|---|
| Element 1 | BPL | Level; moves with Element 4 |
| Element 4 | CaO | Level; Element 4 / Element 1 is supplied as a ratio |
| Element 5 total / reactive | Silica, not CO₂ | Falls when both BPL and CaO rise; the brief lists "SiO₂ réactive" |
| Element 2 | Cadmium | ppm and mg/kg of Element 1 |
| Elements 6, 7 | Fe / Al oxides | Correlated 0.56–0.86 on Axis 02 |
| Elements 3, 8, 9, 11 | Unknown | Element 11 matters most: see section 5 |

### PCA

PC1 (29–40% of variance on Axis 02) opposes Elements 1 and 4 to Element 5. Six components are needed for 80%. PCA is useful to describe pulp families; as a model input it did not improve predictions.

## 3. Cleaning rules

| # | Problem found | Rule |
|---|---|---|
| 1 | `Sheet_01` duplicates the pulp sheet | Do not load it |
| 2 | 7 malformed dates on Axis 01, e.g. `29/032023` | Repair 6 by pattern; map `10/09/224` to 2024-09-10 (it sits between 9 and 11 Sept 2024) |
| 3 | 140 negative concentrations on Axis 01 (96 in Element 3, 44 in Element 17) | Set to missing |
| 4 | Reactive Element 5 > total Element 5 (3 rows) | Keep and flag |
| 5 | Extremes (robust z > 8) | **Keep and flag** |
| 6 | Elements 2 and 8 shift sharply on Axis 01 in April–June 2026 | Keep and flag: possible real change of regime |
| 7 | Cs = 0 (client 2, Feb 2023) | Set to missing |
| 8 | Axis 01 Cs more than 0.3 from the client median: 6.756, 3.558, 3.130, 2.378 | Keep and flag; the median across clients absorbs them |
| 9 | **All 2026 Cs looks like targets**: Axis 02 has 8 distinct values on a rounded grid; Axis 01 clients 2–6 are identical | Main results without 2026, plus a separate "with 2026" result |
| 10 | Missing months (Axis 02: client 1 lacks 3, client 2 lacks 5) | Do not interpolate chemistry or Cs |
| 11 | Axis 01 clients share one pulp profile | Use one series: the monthly median Cs across clients |
| 12 | Two dates exist for client 1; unloading is almost always 0–1 day after analysis | Use the analysis date |
| 13 | Two months have under 10 analyses (client 1, 2024-02: 9; client 2, 2023-07: 3) | Keep, report coverage, test without them |

Do not merge the two axes: their Cs scales differ (about 2.7 and 5.5).

## 4. Candidate features

**Axis 02 (13, present for all clients):** Elements 1, 2 (ppm), 3, 4, 5 total, 5 reactive, 6, 7, 8, 9, 10, 11, and the ratio Element 4 / Element 1. Drop `Element 2 (mg/kg Element 1)`: it is 0.99 correlated with the ppm column.

**Axis 01 (4):** Element 1, ratio Element 4 / Element 1, Element 8, Element 3. With 47 months, more variables would overfit. These four were picked using the whole period, so their scores are optimistic and labelled exploratory.

**Client:** a client-specific level.

**Last known Cs:** only for forecasting. It must **not** be used to compare recipes, because it says nothing about the pulp.

## 5. What is associated with Cs

Correlations are Spearman. "Same year" removes the yearly level, which protects against slow drift.

| Axis | Variable | Overall | Same year | First / second half |
|---|---|---|---|---|
| 01 | Ratio Element 4 / Element 1 | +0.56 | +0.66 | +0.56 / +0.63 |
| 01 | Element 1 | −0.61 | −0.68 | −0.57 / −0.68 |
| 02 | Element 11 | +0.54 | +0.32 | +0.13 / +0.46 |
| 02 | Element 5 total | −0.45 | −0.15 | −0.16 / −0.14 |
| 02 | Ratio Element 4 / Element 1 | +0.09 | −0.01 | −0.18 / +0.08 |

Axis 01 matches the chemistry: more calcium per unit of phosphate needs more acid. On Axis 02 only Element 11 is moderately consistent. These are associations, not proven causes.

## 6. Feature engineering: what was tested

Axis 02, MAE (lower is better). Each month is predicted using only earlier months. Period A = 2023-07 → 2024-06 (26 rows); period B = 2024-07 → 2025-12 (54 rows).

**Baselines**

| | A | B |
|---|---|---|
| Last known Cs | 0.0312 | 0.0249 |
| Brief's reference: Element 1 + ratio | 0.0318 | 0.0650 |
| Client mean | 0.0330 | 0.0667 |

**Monthly summaries (mappings), with Ridge**

| | A | B | Decision |
|---|---|---|---|
| Median | 0.0330 | 0.0521 | **Base**: robust to extremes |
| Mean | 0.0330 | 0.0518 | Same; kept in the comparison |
| Q10 / Q90 | 0.0330 / 0.0330 | 0.0514 / 0.0570 | No reliable gain |
| Median + std / + IQR | 0.0330 / 0.0330 | 0.0557 / 0.0549 | Worse: variability adds noise |
| Median, client by client | 0.0352 | 0.0514 | Equivalent; pooling kept for simplicity |
| Median, last 18 months only | 0.0331 | 0.0484 | Challenger |

**Models**

| | A | B |
|---|---|---|
| Aggregate GP | 0.0330 | 0.0497 |
| KME kernel ridge | 0.0329 | 0.0491 |
| Elastic Net / PLS (2) | 0.0330 / 0.0343 | 0.0560 / 0.0536 |
| Additive splines (GAM-like) | 0.0330 | 0.0524 |
| Gradient boosting / Random Forest | 0.0427 / 0.0355 | 0.0510 / 0.0509 |

**Ablation.** Removing **Element 11** raises the error by 0.0054 in period B. No other element exceeds 0.0013. In period A nothing matters, because Ridge uses almost no chemistry.

**Interactions.** All 78 pairs were tested. A pair counts only if its product beats both the "additive + squares" model and the plain linear model by more than 0.001 in both periods. **None does.** No interaction is confirmed.

**Forward selection**, redone before each period, picks Elements 6 and 7 for A and the ratio for B, and does not improve on the client mean (0.0331 and 0.0667). The selection is unstable, which is why the full 13-variable Ridge is preferred.

Period B has now been looked at many times, so it is no longer an untouched test. A true test needs new measured months.

## 7. Mathematical formulation

**Indices.** Client $c$, month $m$, day $d$, element $j = 1..p$.

**Input.** The analyses of the month, $x_{c,m,i} \in \mathbb{R}^p$ for $i = 1..n_{c,m}$, summarized element by element:

$$\phi_{c,m,j} = \operatorname{median}_i\; x_{c,m,i,j}$$

**Output.** $y_{c,m}$ = Cs of client $c$ in month $m$ (a continuous number, so this is **regression**), plus a 90% interval.

**Main model.** With $\tilde\phi$ standardized on the training months only:

$$\hat y_{c,m} = b_c + \beta^\top \tilde\phi_{c,m}, \qquad
\hat\beta = \arg\min_\beta \sum_{(c,m) \in \text{train}} \left(y_{c,m} - b_c - \beta^\top \tilde\phi_{c,m}\right)^2 + \lambda \lVert\beta\rVert_2^2$$

$b_c$ is the client's mean Cs over the training months. $\lambda$ is chosen inside the training months.

**Challenger: aggregate-output GP.** A hidden daily Cs $f$ is averaged over the month:

$$y_{c,m} - b_c = \frac{1}{n_{c,m}}\sum_{i} f(x_{c,m,i}) + u_c + \varepsilon, \qquad f \sim \mathcal{GP}(0, \sigma_f^2 k), \quad u_c \sim \mathcal N(0, \sigma_c^2), \quad \varepsilon \sim \mathcal N(0, \sigma_n^2)$$

$$K_{ab} = \frac{\sigma_f^2}{n_a n_b}\sum_{i,j} e^{-\gamma \lVert x_{a,i} - x_{b,j}\rVert^2} + \sigma_c^2\,\mathbf 1[c_a = c_b] + \sigma_n^2\,\mathbf 1[a = b]$$

**Evaluation.** For each test month $m$, train on months $< m$ only, then compute
$\text{MAE} = \frac1N\sum|y - \hat y|$ and $\text{bias} = \frac1N\sum(\hat y - y)$.
Never shuffle months or copy the monthly Cs onto daily rows: both leak information.

**Interval.** $\hat y \pm q$, where $q$ is the 90% quantile of past absolute errors. Its real coverage must be measured; the GP's own 90% intervals covered only 78%.

**Two different questions:**
1. *Evaluate a pulp* (the brief, and the optimizer): chemistry + client → Cs. No past Cs.
2. *Forecast next month*: past Cs may be used.

### Input and output contract

| | Accepted |
|---|---|
| Input | One **monthly** profile (13 values) + client + axis |
| Single analysis | Allowed only as "a month entirely like this profile"; not a validated per-sample prediction |
| Output | Expected monthly Cs in the axis's own unit, a 90% interval, and warnings |
| Warnings | Missing element, value outside the training range, unusual combination (regularized Mahalanobis distance above the 99th percentile of left-out training rows) |

The model does not need variances or quantiles, so it never has to invent them.

## 8. Recommended models

| Role | Model | Why |
|---|---|---|
| Baselines | Client mean, last known Cs, Element 1 + ratio | The brief requires the third; the first two show whether chemistry helps |
| **Main** | **Ridge with client effect** | Suits small data and correlated elements; falls back to the client mean when there is no signal |
| Challengers | Aggregate GP; Ridge on the last 18 months | Possible gain in B, none in A |
| Comparators | Elastic Net, PLS, additive splines, gradient boosting | No gain over Ridge in both periods |
| Later | Stoichiometric model + correction | Needs confirmed identities and units |
| Avoid | Deep learning | 111 examples are far too few |

Axis 01 gets its own small Ridge. It beat the mean in 2023-07 → 2024-11 (0.0093 vs 0.0117) but not in 2022-07 → 2023-06 (0.0038 vs 0.0025).

## 9. Relations between elements

On client 1, Axis 02, after controlling for the other elements (shrunk partial rank correlation), the strongest links are 6–7 (+0.60), 1–5 reactive (−0.44), 1–4 (+0.42), 2–3 (+0.41) and 5 total–5 reactive (+0.37). These describe what moves together, not what causes what.

## 10. Deliverables

The five outputs named in the context: **Dependency Map**, **Feature Importance Map**, **Target Response Map**, **Feasible Composition Map** and **Predictive Model Card**.

## 11. What would improve predictions most

In order of expected value:
1. Daily or weekly Cs instead of monthly.
2. Confirmation of whether 2026 is measured. It could add up to 33 client-months on Axis 02.
3. Plant conditions: yield, excess sulfate, temperature, shutdowns. Client 1 rose from 5.48 (2024) to 5.70 (2025), which chemistry does not explain.
4. Tonnage per train and real consumption dates.
5. Element identities, starting with Element 11.

**Question for the team:** should we later test a transport or mixing delay? The context says no, the techniques note says yes. An early trial of a 30-day mixing memory gave 0.047 in period B, with no reliable gain in A.
