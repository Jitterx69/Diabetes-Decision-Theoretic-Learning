# Mathematical and source audit

## Research sources

The corrected historical DOCX has SHA-256 `b7c8ad164f7e072a53de8004ab22632d8e673eea6d1ccc1fb4d89cfe15fd678`. Its tables are transcribed with explicit initial and extended benchmark labels in `experiments/E01_historical_replication/manuscript_tables.csv`. The accompanying directive specifies the decision formulas, beta distributions, numerical fixtures and experiment sequence. The reconstructed IEEE manuscript and historical execution script were unavailable. Exact equivalence to those sources remains unresolved.

## Outcome crosswalk

| Three-category response | Recorded binary 0 | Recorded binary 1 |
|---|---:|---:|
| No diabetes or gestational only | 213,703 | 0 |
| Prediabetes | 4,631 | 0 |
| Diabetes | 0 | 35,346 |

The crosswalk compares all 253,680 records after checking exact predictor equality in original file order. The publisher's dataset description and the corrected manuscript both describe a combined positive class. The distributed binary values contradict that description. Historical fitting retains the recorded binary values. Raw-survey harmonization maps codes 1 and 4 to positive, 2 and 3 to negative, and 7, 9 and missing to unavailable. Associations estimated with these outcomes have different interpretations.

## Thresholds and uncertainty

The decision is positive for scores greater than or equal to the threshold. Search on the **left** of a sorted tie block for sensitivity and specificity. The right-continuous empirical CDF uses the right boundary. A threshold immediately above one represents a universally negative classifier. Empty class cells receive vacuous intervals.

Equal failure allocation across the two classes, domains and groups gives radius `sqrt(log(4 E G / alpha)/(2 n))`. The finite-grid Hoeffding comparison also pays for the threshold count. The inner disparity constraint compares an upper sensitivity with another group's lower sensitivity. The outer constraint reverses those endpoints. Pairwise constraints exclude self-comparisons. Balanced error uses the opposite rate endpoints.

The regularizer is the mean absolute distance to a reference threshold, multiplied by lambda. Enumerate small problems only. The MILP uses a worst-error epigraph and one-hot selectors. LP and cut work on ordered admissible thresholds at each fixed error level. The bound search uses at most G × K distinct domain-maximized levels. Positive regularization permits pruning by the incumbent lower bound. Binary feasibility search alone applies when the penalty is zero. Forced terminal implications can establish infeasibility before the weighted cut. The fractional LP recovery uses a common level set and checks its original objective.

Rational mode represents cut capacities derived from decimal cost increments exactly. Thresholds, empirical rates and implication construction still use floating-point numerical tolerances. Each recovered policy is checked in the original inequalities. An unresolved MILP run cannot establish an exact optimum.

## What the certificate covers

For a fixed scoring rule, prespecified groups and conditionally independent observations, simultaneous coverage gives inner ⊆ population ⊆ outer. The outer minimum lower-bounds the population optimum. A returned inner policy upper-bounds its own population objective on the same event. Empty inner sets can leave the statistical gap unavailable. Disjoint rows, PSU labels or a Kish effective sample size alone do not establish the independent-sampling assumption.

The 168,000 finite-grid Monte Carlo replications sample independent multinomial bin counts with exactly the joint distribution of threshold counts. Their coverage measure concerns the configured threshold grid. A separate explicit-score beta experiment uses both sides of every ordered observation and measures full-CDF coverage. Report the two coverage estimates with their own denominators.

## Implementation choices requiring author review

| Item | Choice in this repository | Consequence |
|---|---|---|
| Historical split identity | Stratified 60/40, then partition the remainder equally with seed 42 | Sample counts match. Historical row membership is unknown. |
| Historical threshold increment | 0.01, lowest maximizing grid point | Manuscript specifies the endpoints. Exact source script is missing. |
| Historical PR area | Average precision | Trapezoidal integration can give different values. |
| Reconstructed predictors | Age category, BMI, general health, leisure activity and lifetime smoking | Provisional five-feature developmental model |
| Sigmoid calibration | Nonnegative slope with a quadratic penalty on slope | Exact manuscript penalty convention requires confirmation. |
| Reference specificity | Closest aggregate specificity, equally weighted domains and empirical negative group mixtures | Deterministic first-grid tie rule |
| Figure 06 operating point | Sensitivity 0.75 and specificity 0.875 from the illustrative beta model | The Section VI operating point needs verification. |
| Joint-response predictors | Separate H and S main effects for recorded status and the historical adjustment set. Interaction intercept and status | Provisional design. Joint interaction coefficients are conditional log odds ratios. |
| External confirmatory evaluation | Frozen content hashes and a one-use access receipt | The 2023 performance endpoint remains unopened until protocol reconciliation or explicit exploratory evaluation. |

The historical first table and extended benchmark reflect different settings. Agreement in cohort counts does not establish agreement in trained classifiers. Rounding a reported p-value to zero would also be misleading. Very small Pearson chi-square p-values can underflow in the machine-readable historical regression output.

The fitted reference threshold depends on the policy sample. The objective enclosure uses that same realized reference in both optimization problems. It does not identify an optimum for a different reference chosen in the population.

The survey-weighted joint sensitivity analysis uses complete-case records from each development year and a weighted within-year standardization reference. Its year-specific adjustment set includes age, BMI, general health, exercise, smoking and recorded sex. It is separate from the historical H/S regression adjustment set. The interaction standard error uses a stratified PSU sandwich estimate where estimable.
