# Diabetes Decision-Theoretic Learning

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25226151.svg)](https://doi.org/10.5281/zenodo.25226151)
![Python](https://img.shields.io/badge/Python-3.12-blue)
![Computing](https://img.shields.io/badge/Computing-CPU%20compatible-green)
![Research](https://img.shields.io/badge/Research-cross--sectional%20survey-purple)
![External evaluation](https://img.shields.io/badge/2023%20performance-reserved-orange)

A computational research repository for heterogeneous diabetes-status classification, constrained deterministic decision policies, finite-sample uncertainty, graph-based optimization, and observational comorbidity analysis.

The central question is how to convert a fixed scalar classification score into subgroup-dependent decisions while imposing sensitivity, specificity, and disparity requirements across represented survey domains. The implementation connects conditional empirical distributions to simultaneous statistical envelopes, conservative and necessary feasible sets, and independently checked finite-grid optimization procedures. A separate historical replication preserves the original machine-learning and explainability investigation.

The research directive attributes the planned extension to **Ommjeet Panda and Mohit Ranjan, Department of Robotics and AI**. The supplied corrected historical manuscript names Ommjeet Panda. The intended publication venue is an IEEE journal or transactions publication. Publication acceptance and peer-reviewed novelty have not been established. The badges describe the repository's configuration and research scope.

## Reading this repository

Begin with the problem formulation and outcome audit before interpreting the numerical results. The experiments use cross-sectional, self-reported survey observations. The estimand is recorded contemporaneous status. The comorbidity analyses estimate associations with recorded heart disease and stroke. Temporal validation concerns transfer between survey years.

The current release contains 34 passing tests, 17 numbered scientific figures, and 19 result references checked by the release verifier. That final count includes JSON and crosswalk artifacts as well as tabular estimates. The full report identifies each producing run. The 2023 performance evaluation remains reserved while the reconstructed manuscript protocol awaits reconciliation.

- [Research results and artifact paths](outputs/reports/RESEARCH_RESULTS.md)
- [Machine-readable result manifest](outputs/reports/result_manifest.json)
- [Figure index](outputs/figures/README.md)
- [Mathematical audit](docs/MATHEMATICAL_AUDIT.md)
- [Experiment registry](docs/EXPERIMENT_REGISTRY.md)
- [Reproduction guide](docs/REPRODUCIBILITY.md)
- [Verification log](docs/VERIFICATION.txt)

## Research motivation and architecture

A scalar score orders observations by a fitted statistical association. A decision rule adds an operating point. When conditional score distributions vary with demographic group or survey year, a common operating point can generate different sensitivities and specificities. Threshold optimization therefore becomes a constrained decision problem even when the underlying score is held fixed.

The architecture investigates a common threshold vector across represented domains, with a separate threshold for each designated age group. Domain-specific performance enters through the conditional score laws. The worst domain–group balanced error defines the risk term. A reference-threshold penalty controls the extent of departure from an aggregate operating point.

The methodological focus is the connection between simultaneous empirical-process bounds and a closure representation of ordered threshold implications. The repository supplies executable evidence for that connection on finite instances. Whether its formulation constitutes a new theoretical contribution requires comparison with the reconstructed manuscript and the relevant literature.

```mermaid
flowchart TD
    R[Immutable survey releases and codebooks] --> H[Response audit and harmonization]
    H --> P[Disjoint analytical partitions]
    P --> T[Training and hyperparameter tuning]
    T --> C[Independent calibration selection]
    C --> S[Fixed scalar score]
    P --> D[Policy estimation observations]
    S --> F[Conditional empirical score distributions]
    D --> F
    F --> B[Simultaneous operating-characteristic bands]
    B --> I[Inner conservative feasible set]
    B --> O[Outer necessary feasible set]
    I --> G[Parametric graph closure and minimum cut]
    O --> L[Lower objective bound]
    G --> U[Policy and upper objective bound]
    U --> E[Held-out evaluation]
    L --> Q[Statistical optimality enclosure]
    U --> Q
```

Training, tuning, calibration, policy estimation, and evaluation have distinct statistical responsibilities. Preprocessing parameters are fitted with the estimator. Calibration family selection uses folds inside its designated sample. A fixed fitted score is then evaluated on the policy sample to construct the decision coefficients. The reported primary comparison applies two threshold policies to that same score.

## Notation and decision target

| Symbol | Meaning |
|---|---|
| $E,e$ | Number of represented domains and a domain index |
| $G,g$ | Number of decision groups and a group index |
| $Y$ | Recorded binary outcome for the specified cohort |
| $S=s(X)$ | Fixed fitted score |
| $T=\{t_0,\ldots,t_{K-1}\}$ | Ordered finite threshold family |
| $\tau_g$ | Threshold assigned to group $g$ |
| $n_{egy}$ | Conditional policy-sample count |
| $a_g,b_g$ | Sensitivity and specificity floors |
| $\delta$ | Maximum within-domain sensitivity disparity |
| $\alpha$ | Simultaneous statistical failure budget |
| $\lambda,\tau_{\mathrm{ref}}$ | Penalty coefficient and reference threshold |

The deterministic classifier is

$$h_\tau(x,g)=\mathbf{1}\{s(x)\geq\tau_g\}.$$

Its conditional score distribution and operating characteristics are

$$F_{egy}(t)=\Pr(S\leq t\mid E=e,G=g,Y=y),$$

$$\operatorname{Se}_{eg}(t)=1-F_{eg1}(t^-),\qquad
\operatorname{Sp}_{eg}(t)=F_{eg0}(t^-).$$

The left limit is essential for scores tied at a threshold. Every tied score equal to the threshold receives a positive decision. The implementation obtains counts strictly below a threshold through sorted-array search with `side="left"`. The ordinary right-continuous empirical CDF uses `side="right"`.

The threshold family contains score endpoints. When needed, a representable value immediately above one adds the all-negative operating point. Empty conditional strata produce vacuous uncertainty bands and explicit count diagnostics.

## Simultaneous empirical-process envelopes

For each nonempty conditional cell, the empirical CDF is

$$\widehat F_{egy}(t)=\frac{1}{n_{egy}}\sum_{i:E_i=e,G_i=g,Y_i=y}\mathbf{1}\{S_i\leq t\}.$$

Under independent conditional sampling for a fixed score, the DKW–Massart inequality supplies

$$\Pr\!\left(\sup_t|\widehat F_{egy}(t)-F_{egy}(t)|>\epsilon_{egy}\right)
\leq 2\exp(-2n_{egy}\epsilon_{egy}^2).$$

Prespecify positive cell failure budgets with $\sum_{e,g,y}\alpha_{egy}\leq\alpha$. Taking

$$\epsilon_{egy}=\sqrt{\frac{\log(2/\alpha_{egy})}{2n_{egy}}}$$

and a union bound yields simultaneous coverage. Equal allocation gives

$$\alpha_{egy}=\frac{\alpha}{2EG},\qquad
\epsilon_{egy}=\sqrt{\frac{\log(4EG/\alpha)}{2n_{egy}}}.$$

Apply these radii to the empirical sensitivity and specificity, clipping to the unit interval,

$$L^{\mathrm{Se}}_{eg}=\max(0,\widehat{\mathrm{Se}}_{eg}-\epsilon_{eg1}),\quad
U^{\mathrm{Se}}_{eg}=\min(1,\widehat{\mathrm{Se}}_{eg}+\epsilon_{eg1}),$$

$$L^{\mathrm{Sp}}_{eg}=\max(0,\widehat{\mathrm{Sp}}_{eg}-\epsilon_{eg0}),\quad
U^{\mathrm{Sp}}_{eg}=\min(1,\widehat{\mathrm{Sp}}_{eg}+\epsilon_{eg0}).$$

Sensitivity envelopes are nonincreasing in the threshold. Specificity envelopes are nondecreasing. Balanced-error bounds are

$$L^B_{eg}=1-\frac{U^{\mathrm{Se}}_{eg}+U^{\mathrm{Sp}}_{eg}}{2},\qquad
U^B_{eg}=1-\frac{L^{\mathrm{Se}}_{eg}+L^{\mathrm{Sp}}_{eg}}{2}.$$

The implementation also supports a finite-grid Hoeffding baseline with an additional threshold multiplicity factor. Optimizing thresholds after constructing uniform bands is covered by the simultaneous event. Selecting additional fitted score functions on the same policy observations introduces another selection problem and needs its own multiplicity treatment.

Complex BRFSS sampling does not automatically satisfy conditional independent sampling. DKW output here is a working-model certificate. Survey-population uncertainty uses separate design information and estimators.

## Inner and outer feasible sets

The population constraints require, for every represented domain and group,

$$\operatorname{Se}_{eg}(\tau_g)\geq a_g,\qquad
\operatorname{Sp}_{eg}(\tau_g)\geq b_g,$$

$$\operatorname{Se}_{eg}(\tau_g)-\operatorname{Se}_{eh}(\tau_h)\leq\delta
\quad\text{for every }g\ne h.$$

For the conservative inner set, impose the lower envelopes on the absolute floors and the adverse endpoints on disparity,

$$L^{\mathrm{Se}}_{eg}(\tau_g)\geq a_g,\quad
L^{\mathrm{Sp}}_{eg}(\tau_g)\geq b_g,\quad
U^{\mathrm{Se}}_{eg}(\tau_g)-L^{\mathrm{Se}}_{eh}(\tau_h)\leq\delta.$$

For the necessary outer set, use

$$U^{\mathrm{Se}}_{eg}(\tau_g)\geq a_g,\quad
U^{\mathrm{Sp}}_{eg}(\tau_g)\geq b_g,\quad
L^{\mathrm{Se}}_{eg}(\tau_g)-U^{\mathrm{Se}}_{eh}(\tau_h)\leq\delta.$$

On simultaneous coverage,

$$\mathcal F_{\mathrm{inner}}\subseteq\mathcal F_{\mathrm{population}}
\subseteq\mathcal F_{\mathrm{outer}}.$$

| Computed condition | Interpretation under the stated coverage assumptions |
|---|---|
| Inner set nonempty | A conservatively feasible policy can be returned |
| Inner empty and outer nonempty | Statistical indeterminacy |
| Outer empty | Incompatibility of the population requirements on the coverage event |
| Solver unresolved | Computational status prevents the corresponding conclusion |

A separate minimum-uniform-relaxation diagnostic measures how much the floors and disparity cap would have to change. Its output describes a different optimization problem.

## Regularized minimax objective and statistical enclosure

Define

$$\Omega(\tau)=\frac1G\sum_g|\tau_g-\tau_{\mathrm{ref}}|,$$

$$J^+(\tau)=\max_{e,g}U^B_{eg}(\tau_g)+\lambda\Omega(\tau),\qquad
J^-(\tau)=\max_{e,g}L^B_{eg}(\tau_g)+\lambda\Omega(\tau).$$

The computed enclosure is

$$J_{\mathrm{lower}}=\min_{\tau\in\mathcal F_{\mathrm{outer}}}J^-(\tau),\qquad
J_{\mathrm{upper}}=\min_{\tau\in\mathcal F_{\mathrm{inner}}}J^+(\tau).$$

For a returned conservative policy $\widehat\tau$, simultaneous coverage implies

$$J_{\mathrm{lower}}\leq J^*_{\mathrm{population}}
\leq J_{\mathrm{population}}(\widehat\tau)\leq J_{\mathrm{upper}}.$$

The statistical gap is $J_{\mathrm{upper}}-J_{\mathrm{lower}}$ when both bounds are available. The unknown population optimum is computed only in analytically specified synthetic experiments. The empirical reference threshold is selected on policy observations; the enclosure concerns the same realized reference in both problems.

The sufficient margin-dependent stratum requirement implemented for diagnostics is

$$n_{\mathrm{required}}=\left\lceil\frac{8\log(4EG/\alpha)}{\gamma^2}\right\rceil,$$

with adequacy ratio $n\gamma^2/[8\log(4EG/\alpha)]$. This is a sufficient bound. Its potentially large magnitude is part of the finite-sample conservatism being investigated.

## Four optimization representations

### Exhaustive finite-grid oracle

For small instances, enumerate $K^G$ policies, evaluate the original constraints, and select the feasible policy of minimum objective. An explicit candidate-count guard prevents accidental exponential enumeration. This oracle provides an independent reference for randomized solver-equivalence tests and the two-group synthetic illustration.

### Mixed-integer epigraph formulation

Introduce binary selectors $z_{gk}$ satisfying $\sum_k z_{gk}=1$, and a continuous epigraph variable $u$. For the inner problem,

$$u\geq\sum_k U^B_{eg}(t_k)z_{gk}\quad\forall e,g,$$

$$\sum_k L^{\mathrm{Se}}_{eg}(t_k)z_{gk}\geq a_g,\qquad
\sum_k L^{\mathrm{Sp}}_{eg}(t_k)z_{gk}\geq b_g,$$

$$\sum_k U^{\mathrm{Se}}_{eg}(t_k)z_{gk}
-\sum_k L^{\mathrm{Se}}_{eh}(t_k)z_{hk}\leq\delta.$$

Minimize

$$u+\frac{\lambda}{G}\sum_{g,k}|t_k-\tau_{\mathrm{ref}}|z_{gk}.$$

SciPy's HiGHS interface supplies termination status, primal objective, dual bound and MIP gap. The implementation treats unresolved optimization explicitly and independently checks any accepted policy against the original coefficients.

### Ordered cumulative linear program

At a fixed worst-error bound $r$, remove thresholds violating any absolute requirement or the error bound. Keep the order of the remaining candidates $v_{g,0},\ldots,v_{g,m_g-1}$. Admissible candidates can have gaps in the original grid.

For selected index $k_g$, define cumulative coordinates

$$x_{g,j}=\mathbf1\{k_g\geq j\},\qquad x_{g,0}=1,\quad x_{g,m_g}=0.$$

Chain inequalities impose $x_{g,j+1}\leq x_{g,j}$. The monotone disparity implications take the form

$$x_{h,j}\leq x_{g,R_{g\leftarrow h}(j)}.$$

The required index aggregates domain-specific requirements by their maximum. The continuous relaxation is an order-polytope problem. A fractional optimal solution is recovered through a common level cut of all coordinates, with feasibility and objective checks. Independent coordinate rounding would not preserve these implications.

### Minimum-cut closure formulation

Create vertices for free cumulative coordinates. The source represents a coordinate fixed to one and the sink a coordinate fixed to zero. A hard directed arc enforces each chain or intergroup implication. A source-to-sink path consisting of hard arcs establishes infeasibility immediately.

The regularization costs telescope,

$$c_{g,j}=\frac\lambda G|v_{g,j}-\tau_{\mathrm{ref}}|,\qquad
w_{g,j}=c_{g,j}-c_{g,j-1},$$

$$c_{g,k_g}=c_{g,0}+\sum_{j=1}^{m_g-1}w_{g,j}x_{g,j}.$$

Positive increments create arcs from a vertex to the sink. Negative increments create arcs from the source to that vertex. Hard implication capacity satisfies

$$M>\sum_{g,j}|w_{g,j}|.$$

Repeated arcs have their capacities accumulated. The minimum cut identifies a closed set of cumulative vertices. Recovery maps that set to deterministic thresholds and recomputes the original minimax objective.

The reference implementation uses NetworkX residual flow. The rational-capacity option preserves decimal cost increments as fractions. Operating coefficients and implication comparisons still use declared floating-point tolerances.

### Parametric global recovery

The candidate error levels can be reduced to

$$\mathcal V=\operatorname{unique}\left\{\max_e U^B_{eg}(t_k):g,k\right\},\qquad |\mathcal V|\leq GK.$$

If $C(r)$ is the minimum regularization cost among feasible policies at bound $r$, solve

$$\min_{r\in\mathcal V}\{r+C(r)\}.$$

The general regularized problem checks candidate levels and can prune levels exceeding the incumbent objective. When $\lambda=0$, monotone feasibility permits binary search for the smallest feasible level. The same construction applies to the outer problem with its corresponding coefficients.

## Analytical verification problem

The positive and negative conditional scores follow

$$S^+_{eg}\sim\operatorname{Beta}(P_{eg},1),\qquad S^-_{eg}\sim\operatorname{Beta}(1,Q_{eg}),$$

$$P=\begin{pmatrix}2&3\\1.8&2.7\end{pmatrix},\qquad
Q=\begin{pmatrix}3&2.5\\2.7&2.3\end{pmatrix}.$$

Therefore

$$\operatorname{Se}_{eg}(t)=1-t^{P_{eg}},\qquad
\operatorname{Sp}_{eg}(t)=1-(1-t)^{Q_{eg}}.$$

The fixture has two domains, two groups, thresholds spaced by 0.05, sensitivity and specificity floors 0.60, disparity 0.15, penalty 0.10 and reference 0.50. At $n=2000$ and $\alpha=0.05$, the radius is 0.037974731717.

| Quantity | Independently computed value |
|---|---:|
| Candidate policies | 441 |
| Population feasible policies | 37 |
| Inner feasible policies | 12 |
| Outer feasible policies | 47 |
| Population-optimal thresholds | (0.50, 0.50) |
| Conservative thresholds | (0.45, 0.55) |
| Population optimum | 0.220533820209 |
| Lower objective bound | 0.182559088492 |
| Conservative upper objective | 0.261286164339 |
| Statistical gap | 0.078727075847 |

The deterministic illustration centers bands on analytical rates. The Monte Carlo experiment centers them on sampled rates. Their different constructions are recorded in the artifact classifications.

## Learning and probability calibration

The reusable estimator collection includes logistic regression, decision tree, random forest, XGBoost, LightGBM, multilayer perceptron, stacked generalization, majority classification and prevalence-only probabilities. Scaling and imputation are inside fitted pipelines. Stacking uses five-fold out-of-fold base predictions for meta-training.

The historical extended configuration uses a depth-6 tree, 200 depth-12 forest trees, 300 depth-5 XGBoost trees with learning rate 0.05 and row/column sampling 0.8, 300 LightGBM trees with 31 leaves, and MLP hidden layers of 64 and 32. Logistic regression has a 1,000-iteration limit. The historical comparison includes class weighting, random undersampling and SMOTE for logistic regression and XGBoost. Historical SMOTE can interpolate ordinal survey values; its representation is part of the replication limitation.

The reconstructed primary architecture is XGBoost. Average precision selects hyperparameters on the tuning split, with deterministic first-configuration tie handling. The configured search is provisional until reconciled with the missing reconstructed manuscript. Secondary architecture checks use logistic regression and LightGBM.

The sigmoid calibration family is

$$c(u)=\operatorname{sigmoid}(au+b),\qquad a\geq0.$$

The implemented loss is mean binary logarithmic loss plus a quadratic slope penalty,

$$\frac1n\sum_i\left[\log(1+e^{au_i+b})-y_i(au_i+b)\right]+\frac\rho2a^2.$$

Identity and nondecreasing isotonic calibration complete the family comparison. Calibration-only cross-validation selects the family. Independent policy-sample diagnostics report Brier score, logarithmic loss, bin-based expected calibration error, joint intercept and slope, unique score counts, ROC-AUC and average precision. Isotonic ties can alter ranking metrics. A strictly increasing transformation preserves order-based discrimination subject to numerical precision.

## Decision comparators and independent inference

The comparison set includes default global threshold, global F1, global balanced accuracy, independently optimized group balanced accuracy, randomized equal-opportunity and equalized-odds mixtures, empirical constrained minimax, conservative shared threshold and conservative subgroup minimax. Randomized baselines retain mixture weights and expected rates. An additional MILP maximizes minimum sensitivity under a matched aggregate-specificity band.

The primary global comparator is chosen exclusively on policy observations by minimizing its specificity difference from the proposed policy. Both policies are applied unchanged to held-out observations. The primary contrasts are

$$D_{\mathrm{Se}}=\min_g\operatorname{Se}_{g}^{\mathrm{proposed}}
-\min_g\operatorname{Se}_{g}^{\mathrm{matched}},\qquad
D_{\mathrm{Sp}}=\operatorname{Sp}^{\mathrm{proposed}}-\operatorname{Sp}^{\mathrm{matched}}.$$

Simultaneous component sensitivity intervals are projected through the minimum functional. Paired negative-class discordances bound the specificity difference. The configured joint error budget assigns 0.025 to each contrast family. The endpoint requires a positive lower sensitivity-contrast bound, observed improvement at least 0.10, and the complete specificity interval inside (-0.02, 0.02).

The implemented internal comparison involves 79,090 held-out development-year observations. Group thresholds are 0.035, 0.175 and 0.227; the matched threshold is 0.175. The observed minimum-sensitivity difference is approximately 0.4783, with projected bounds 0.4042–0.5439. The specificity difference is approximately 0.00225, with bounds -0.00214–0.00664. These are internal unweighted sample results. The external endpoint is still reserved.

DeLong comparisons concern fitted score discrimination. McNemar comparisons concern paired classification correctness. Holm adjustment supports secondary test families. Undefined denominators remain explicit. Threshold changes leave score-based ROC-AUC and average precision unchanged when the score and evaluated observations are identical.

## Monte Carlo and computational experiments

The publication simulation grid has eight scenarios, seven sample sizes, three nominal failure probabilities and 1,000 replications per combination, totaling 168,000 trials. Scenarios include a strictly feasible optimum, boundary optimum, feasible set without an interior, incompatible requirements, unequal conditional counts, quantized scores, changed score shapes and stronger domain heterogeneity. Each scenario's analytical feasibility category is verified before simulation.

Independent seed-sequence streams drive sampling. Multinomial interval counts reproduce the joint empirical counts at the finite threshold grid efficiently. A separate experiment generates explicit beta scores and evaluates both sides of every jump to check full-CDF coverage.

At conditional sample size 2,000 and alpha 0.05, principal finite-grid coverage was 982/1,000. The separate full-CDF coverage was 951/1,000. These measurements use different coverage events. Event-frequency tables include exact binomial intervals, Monte Carlo standard errors and denominators. Conditional invalidity is measured among returned policies; its denominator differs from the unconditional false-certification probability.

The computational grid varies domains in {1,2,3,5}, groups in {2,3,6,10,20} and thresholds in {21,101,501,1001}. The recorded 90-second publication run completed 185 optimal trials, recorded one timeout and marked 1,414 budget exclusions. Runtime, residuals, graph sizes and process peak RSS appear in trial tables. RSS is a process-lifetime high-water mark and includes earlier allocations.

## Distributional stress and explainability

Under pure prevalence shift with fixed sensitivity $u$ and specificity $v$,

$$\operatorname{PPV}(\pi)=\frac{\pi u}{\pi u+(1-\pi)(1-v)},$$

$$F_1(\pi)=\frac{2\pi u}{\pi(1+u)+(1-\pi)(1-v)},\qquad
\operatorname{BER}=1-\frac{u+v}{2}.$$

Changes in subgroup mixture can also alter aggregate conditional rates. The beta-law stress experiment modifies shape parameters through $P'=Pe^{\xi_+}$ and $Q'=Qe^{\xi_-}$ and evaluates the original fixed policy. Kolmogorov distances quantify distribution change.

Historical explainability uses raw-log-odds Tree SHAP on a seeded sample of 3,000 held-out records and average-precision permutation importance on the full test set with five repeats. The tree-path-dependent convention is recorded in the output. Developmental reliance analysis compares rank stability across domains and repeats using Spearman, Kendall and top-k Jaccard measures.

For a fixed group threshold,

$$m(x,g)=s(x)-\tau_g,\qquad m(s,g)-m(s,h)=\tau_h-\tau_g.$$

Threshold-induced disagreement lies in the half-open score interval between thresholds. The repository measures this mass directly. The primary age-permutation analysis keeps the original group assignment. Deliberate group reassignment is evaluated separately. These quantities describe score reliance and policy behavior under the recorded observational distribution.

## Joint comorbidity model

Let $H$ indicate recorded heart disease or myocardial infarction and $S$ indicate recorded stroke. The joint log-linear law is

$$p_{ab}(y,z)=\frac{\exp(a\eta_H+b\eta_S+ab\eta_{HS})}
{1+e^{\eta_H}+e^{\eta_S}+e^{\eta_H+\eta_S+\eta_{HS}}},\quad a,b\in\{0,1\}.$$

Stable log-sum-exp evaluation gives normalized probabilities. The conditional cross-product odds ratio is

$$\psi(y,z)=\frac{p_{11}p_{00}}{p_{10}p_{01}}=e^{\eta_{HS}}.$$

With a recorded-status coefficient $\gamma_Y$ in the interaction predictor,

$$\log\psi(1,z)-\log\psi(0,z)=\gamma_Y.$$

The implementation supplies likelihood gradients and information matrices, numerical derivative checks, rank checks, convergence diagnostics and conditioning checks. Standardization averages predicted joint probabilities over an explicitly identified reference distribution. Conditional interaction coefficients and marginal prevalence contrasts answer different statistical questions.

Historical crude and adjusted logistic associations control for age, sex, BMI, high blood pressure, high cholesterol, smoking and physical activity. The reproduced adjusted odds ratios are approximately 1.782 for heart disease and 1.686 for stroke. The joint historical interaction design is provisional pending the reconstructed manuscript. Its standardization reference is the retained historical cohort.

The survey-weighted joint sensitivity analysis uses year-specific complete cases and a stated adjustment set. PSU linearization supplies uncertainty where estimable. Singleton design strata leave affected intervals unavailable. These cross-sectional associations do not identify causal effects.

## Survey design and inferential scope

Survey weights, strata, PSUs, jurisdiction and year are retained outside the predictor matrix. Weighted prevalence and ratio estimators use the full design with domain inclusion indicators. Stratified PSU totals determine the covariance calculation. The optional R script exposes an independently executable survey workflow.

The Kish concentration diagnostic is

$$n_{\mathrm{eff}}=\frac{(\sum_iw_i)^2}{\sum_iw_i^2}.$$

It describes weight concentration. Substituting it into an independent-sampling DKW bound would require an additional concentration result. Held-out analytical subsampling also requires design-specific consideration before a population interpretation of performance intervals.


## Data sources and harmonization

### Input releases

Every ZIP archive was checked for its intended member and CRC integrity. The four acquisition receipts in `data/manifests/` record URL, bytes, SHA-256, member list and UTC ingestion time. Archives were downloaded to the workspace and ingested through the local-file path. The full release hashes are retained in the portable archive. A changed release requires explicit reconciliation.

| Source | Rows read | Analytical cohort | Role |
|---|---:|---:|---|
| Processed binary BRFSS 2015 | 253,680 | 229,474 exact-row-unique records | Historical replication |
| Raw BRFSS 2015 | 441,456 | 402,780 | Development |
| Raw BRFSS 2019 | 418,268 | 388,109 | Development |
| Raw BRFSS 2023 | 433,323 | 407,605 | Reserved external domain |

Raw cohort counts include 48 common state/DC jurisdiction codes, known age group and known recorded combined outcome. The eligibility rule first limits `_STATE` to the US state/DC range and then intersects actual coverage across years. It preserves eligible respondents with missing predictors. Imputation is fitted on the training partition. Historical observations are never pooled with the raw-survey development observations.

The Kaggle publisher identifies the processed release as CC0 and documents the 0/1/2 coding. Its binary target description conflicts with its distributed data. UCI dataset 891 is an alternate distribution with its own metadata. This study used the named full Kaggle binary CSV. The balanced CSV was excluded. [Kaggle release](https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset) · [UCI metadata](https://archive.ics.uci.edu/dataset/891/cdc+diabetes+health+indicators)

The CDC annual pages publish the survey files, questionnaires, codebooks and comparability notes. The portable repository omits the raw releases. Users can review each publisher's current terms before redistributing any records. [2015 annual release](https://www.cdc.gov/brfss/annual_data/annual_2015.html) · [2019 annual release](https://www.cdc.gov/brfss/annual_data/annual_2019.html) · [2023 annual release](https://www.cdc.gov/brfss/annual_data/annual_2023.html)

### Variable lineage

`configs/cohort_harmonization.yaml` contains year-specific aliases, permissible codes and transforms. `data/manifests/codebook_evidence.csv` gives a source URL, release-document checksum and relevant codebook text for each of 39 year–field pairs. Age categories 1–4, 5–8 and 9–13 correspond to 18–39, 40–59 and 60+. BMI has two implied decimal places. The general-health and exercise variables preserve their survey question semantics. The sex field is available for auditing. Its ascertainment changed across releases. Heart disease and stroke are self-reported outcomes. The design variables are retained separately from predictive features.

`year` plus `source_row` identifies an input row within this study. Identical covariate vectors do not identify a person. Feature-pattern groups use SHA-256 of canonical float64 predictor tuples, excluding the response. Historical duplicate removal uses all original columns including the recorded response. The raw exact-row sensitivity option operates on the designated analytical feature and response projection within year.

The cohort-flow, missingness, prevalence, subgroup counts and multiplicity tables are under `outputs/runs/data-integrity/`. The raw record files, processed survey parquet, and exact partition manifest remain in the working repository. Rebuild them in another environment with `make data`.


## Scientific audit and implementation decisions

### Research sources

The corrected historical DOCX has SHA-256 `b7c8ad164f7e072a53de8004ab22632d8e673eea6d1ccc1fb4d89cfe15fd678`. Its tables are transcribed with explicit initial and extended benchmark labels in `experiments/E01_historical_replication/manuscript_tables.csv`. The accompanying directive specifies the decision formulas, beta distributions, numerical fixtures and experiment sequence. The reconstructed IEEE manuscript and historical execution script were unavailable. Exact equivalence to those sources remains unresolved.

### Outcome crosswalk

| Three-category response | Recorded binary 0 | Recorded binary 1 |
|---|---:|---:|
| No diabetes or gestational only | 213,703 | 0 |
| Prediabetes | 4,631 | 0 |
| Diabetes | 0 | 35,346 |

The crosswalk compares all 253,680 records after checking exact predictor equality in original file order. The publisher's dataset description and the corrected manuscript both describe a combined positive class. The distributed binary values contradict that description. Historical fitting retains the recorded binary values. Raw-survey harmonization maps codes 1 and 4 to positive, 2 and 3 to negative, and 7, 9 and missing to unavailable. Associations estimated with these outcomes have different interpretations.

### Thresholds and uncertainty

The decision is positive for scores greater than or equal to the threshold. Search on the **left** of a sorted tie block for sensitivity and specificity. The right-continuous empirical CDF uses the right boundary. A threshold immediately above one represents a universally negative classifier. Empty class cells receive vacuous intervals.

Equal failure allocation across the two classes, domains and groups gives radius `sqrt(log(4 E G / alpha)/(2 n))`. The finite-grid Hoeffding comparison also pays for the threshold count. The inner disparity constraint compares an upper sensitivity with another group's lower sensitivity. The outer constraint reverses those endpoints. Pairwise constraints exclude self-comparisons. Balanced error uses the opposite rate endpoints.

The regularizer is the mean absolute distance to a reference threshold, multiplied by lambda. Enumerate small problems only. The MILP uses a worst-error epigraph and one-hot selectors. LP and cut work on ordered admissible thresholds at each fixed error level. The bound search uses at most G × K distinct domain-maximized levels. Positive regularization permits pruning by the incumbent lower bound. Binary feasibility search alone applies when the penalty is zero. Forced terminal implications can establish infeasibility before the weighted cut. The fractional LP recovery uses a common level set and checks its original objective.

Rational mode represents cut capacities derived from decimal cost increments exactly. Thresholds, empirical rates and implication construction still use floating-point numerical tolerances. Each recovered policy is checked in the original inequalities. An unresolved MILP run cannot establish an exact optimum.

### What the certificate covers

For a fixed scoring rule, prespecified groups and conditionally independent observations, simultaneous coverage gives inner ⊆ population ⊆ outer. The outer minimum lower-bounds the population optimum. A returned inner policy upper-bounds its own population objective on the same event. Empty inner sets can leave the statistical gap unavailable. Disjoint rows, PSU labels or a Kish effective sample size alone do not establish the independent-sampling assumption.

The 168,000 finite-grid Monte Carlo replications sample independent multinomial bin counts with exactly the joint distribution of threshold counts. Their coverage measure concerns the configured threshold grid. A separate explicit-score beta experiment uses both sides of every ordered observation and measures full-CDF coverage. Report the two coverage estimates with their own denominators.

### Implementation choices requiring author review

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


## Experiment catalogue

Run identifiers, configuration hashes, failures and output paths are indexed in `outputs/reports/result_manifest.json`. E01–E11 directory notes give individual commands. The labels below apply to the outputs they describe.

| Experiment | Classification and execution | Evidence and scope |
|---|---|---|
| E01 historical replication | Historical manuscript-reported result and independently reproduced cohort counts. Newly computed empirical model results. | Seven models, validation-tuned and default thresholds, five-fold base-model CV, imbalance interventions, DeLong, McNemar and subgroup tables. Original initial benchmark remains historical only. |
| E02 data integrity | Newly computed empirical result | Four source archives, 39 codebook entries, cohort flow, response crosswalk, duplicate distribution shift, analytical partition counts and alternative duplicate-treatment summaries. |
| E03 comparative models | Newly computed empirical result | XGBoost, logistic regression, LightGBM, tree, random forest, MLP, stacking, majority and prevalence baselines. Search and calibration histories use disjoint splits. Provisional search space. |
| E04 calibration | Newly computed empirical result | Identity, nonnegative sigmoid and isotonic families. Calibration-only family selection; diagnostics by domain and age group on the independent policy split. |
| E05 decisions | Analytical mathematical result, synthetic numerical result and newly computed empirical result | Four solvers verified on the beta fixture. Empirical group policy, matched threshold, shared-threshold analysis, randomized baselines, matched-specificity MILP and minimum-relaxation diagnostic. |
| E06 Monte Carlo certification | Monte Carlo simulation result | Smoke, development and 168,000 publication-grid replications. Independent explicit-score experiment measures principal full-CDF coverage. Exact event intervals and denominators are retained. |
| E07 computational benchmark | Synthetic numerical result | Smoke and development trials completed. The budgeted publication grid includes optimal terminations, timeout and budget exclusions. Report comparisons at matched dimensions. |
| E08 independent evaluation | Newly computed empirical internal result. Blocked external experiment. | Primary matched-specificity contrast and uncertainty on held-out 2015/2019 respondents. The 2023 performance receipt remains unconsumed pending the reconstructed protocol or an explicit exploratory release. |
| E09 ablation and stress | Newly computed empirical result and synthetic numerical result | Calibration, independent group/shared threshold, domain, floors, disparity and regularization; feature availability and comorbidity proxies; beta-law score perturbation and pure prevalence shift. |
| E10 explainability | Newly computed empirical result | Historical raw-scale SHAP on 3,000 held-out observations, five-repeat full-test permutation analysis, age-specific attribution, cross-domain rank stability and threshold-induced margins. |
| E11 comorbidity | Newly computed empirical result | Crude and adjusted historical odds ratios, joint likelihood, standardized contrasts, annual survey prevalence and a survey-weighted joint sensitivity analysis for development years. |

### Output interpretation

The cohort crosswalk and historical comparison tables allow direct checks against the supplied manuscript. The primary developmental classifier is XGBoost. Model comparisons that reuse policy data do not receive a joint cross-model certificate. Conditional invalidity in E06 has the number of returned policies as its denominator. Zero observed events retain a positive upper confidence bound where defined.

### Failure and resumption records

An initial historical run and analytical run failed during LaTeX table export because Jinja2 was missing. The resolved dependency lock includes Jinja2; both experiments completed on rerun. An initial calibration diagnostic failed on a float32 endpoint during logit transformation. The corrected diagnostic converts metric inputs to float64, clips only for the logit, and reran. Failed run metadata remains available.

External evaluation requires the missing protocol decision. The `freeze` and `external` commands are described in the reproducibility guide. The optional R script requires an R installation and the survey package. The wall-clock-limited solver benchmark can resume as a separate run with a larger explicit budget. No external effect estimate, external performance figure or design-valid certification has been inferred from internal observations.


## Installation and complete execution guide

### Environment and fast verification

Use Python 3.12 on 64-bit Linux. The tested CPU-only environment used Python 3.12.14, a two-CPU cgroup quota and an 8 GiB cgroup memory limit. Source packages live under `src/`. Run commands from the repository root. The lockfile came from the resolved environment. No public remote is configured.

```bash
make setup
make audit lint test smoke analytical
.venv/bin/ddtl diagnostics
```

Each invocation writes under `outputs/runs/<command>/<config-digest-prefix>-<run-id>/`. The unique run ID permits repeats. The metadata records configuration, source fingerprint, software versions, data receipts, seed configuration and partition hashes. Early runs were made before the first commit and have a null commit field. Their source-tree fingerprint is recorded. Failed run metadata is preserved.

### Data and classification

```bash
make data
make reproduce
.venv/bin/ddtl train
.venv/bin/ddtl benchmark-models --models majority prevalence tree rf mlp stack
.venv/bin/ddtl calibration
.venv/bin/ddtl optimize
.venv/bin/ddtl internal
.venv/bin/ddtl demographics
.venv/bin/ddtl ablation
.venv/bin/ddtl duplicate-sensitivity
.venv/bin/ddtl feature-sensitivity
.venv/bin/ddtl reliance
.venv/bin/ddtl explain
.venv/bin/ddtl comorbidity
.venv/bin/ddtl survey
.venv/bin/ddtl survey-joint
```

Local ingestion accepts a publisher ZIP through `.venv/bin/ddtl acquire --dataset historical --local /path/to/publisher.zip` or the equivalent year. Never load untrusted joblib files. Development proportions are 40/10/10/30/10 by domain, age group and recorded class, subject to integer allocation. Hyperparameter ties retain the first configuration in deterministic iteration order. Calibration uses out-of-fold log loss within the calibration split. The policy score file is generated independently on the policy split. Logistic regression and LightGBM provide secondary architecture checks.

The optional R script requires the R survey package and an input CSV containing the **full design** with the analytical inclusion flag. Its invocation is `Rscript src/comorbidity/survey_standardization.R input.csv estimates.csv`. Python's stratified PSU linearization runs separately for each survey year. Singleton strata leave the variance unavailable without an explicit design treatment.

### Simulation and computational budgets

```bash
make monte-carlo PROFILE=publication
.venv/bin/ddtl full-cdf --profile publication
make benchmark PROFILE=publication
.venv/bin/ddtl stress
make figures manuscript-tables
```

The publication grid specifies eight scenarios, seven conditional sample sizes, three alpha values and 1,000 replications. The full-CDF cross-check uses the principal continuous distribution. Benchmark calls record timeouts, enumeration caps, process-lifetime peak RSS and trial status. Use `.venv/bin/ddtl benchmark --profile publication --budget 3600` for a longer run. Compare completed trials at matched dimensions and resource limits.

`make publication` executes the implemented publication-profile developmental workflow. A clean raw-data rebuild and empirical fitting require substantially more resources than the smoke run. Internal evaluation applies to the specified split of 2015 and 2019. After author confirmation of the external protocol, `.venv/bin/ddtl freeze --source <optimize-run-dir>` records the model, decision rule, sources, configuration, partitions and 2023 release fingerprint. Then `.venv/bin/ddtl external` consumes the single-use receipt. The decision to open that endpoint must precede inspecting its performance. A failed attempt is part of the research record.

### Reading the archive

The results report and manifest are under `outputs/reports/`. Read figure JSON files for caption, experiment, source-data hash and classification. Figure-specific CSV, LaTeX insertion snippet and vector/raster exports share a filename stem. Ordinary tables export CSV, Markdown and LaTeX. Large structured score files use Parquet. Runtime figures depend on hardware and load.

The downloadable ZIP includes the source, fitted estimators, development partition manifest, computed results and the current figure set. Raw survey archives and processed/harmonized raw-survey row tables are reacquired with `make data`. The archive retains metadata for superseded figure/report builds. Their earlier exports remain in the working repository. Check the portable release with `.venv/bin/python -m ddtl.verify` after setup.


## Numerical evidence and artifact directory

The following tables are generated from the saved run artifacts. Historical source values and newly computed measurements retain their original labels. Each source link resolves to the actual repository artifact.

### Analytical verification

| problem    | solver        |   objective | thresholds   |   feasible | status   |
|:-----------|:--------------|------------:|:-------------|-----------:|:---------|
| population | enumeration   |    0.220534 | [0.5, 0.5]   |         37 | optimal  |
| population | MILP          |    0.220534 | [0.5, 0.5]   |        nan | optimal  |
| population | cumulative LP |    0.220534 | [0.5, 0.5]   |        nan | optimal  |
| population | minimum cut   |    0.220534 | [0.5, 0.5]   |        nan | optimal  |
| inner      | enumeration   |    0.261286 | [0.45, 0.55] |         12 | optimal  |
| inner      | MILP          |    0.261286 | [0.45, 0.55] |        nan | optimal  |
| inner      | cumulative LP |    0.261286 | [0.45, 0.55] |        nan | optimal  |
| inner      | minimum cut   |    0.261286 | [0.45, 0.55] |        nan | optimal  |
| outer      | enumeration   |    0.182559 | [0.5, 0.5]   |         47 | optimal  |
| outer      | MILP          |    0.182559 | [0.5, 0.5]   |        nan | optimal  |
| outer      | cumulative LP |    0.182559 | [0.5, 0.5]   |        nan | optimal  |
| outer      | minimum cut   |    0.182559 | [0.5, 0.5]   |        nan | optimal  |

[Source data](outputs/runs/analytical/4fdb214e941c-8ac23045/solver_results.csv)

### Historical cohort replication

| quantity   |   reported |   observed |   difference |
|:-----------|-----------:|-----------:|-------------:|
| initial    |     253680 |     253680 |            0 |
| removed    |      24206 |      24206 |            0 |
| retained   |     229474 |     229474 |            0 |
| positive   |      35097 |      35097 |            0 |
| negative   |     194377 |     194377 |            0 |
| train      |     137684 |     137684 |            0 |
| validation |      45895 |      45895 |            0 |
| test       |      45895 |      45895 |            0 |

[Source data](outputs/runs/historical/fe25f3904285-bf24305f/cohort.csv)

### Historical extended benchmark

| model   | strategy   | operating_point   |   threshold |     n |   accuracy |   precision |   sensitivity |   specificity |       f1 |   balanced_accuracy |   balanced_error |
|:--------|:-----------|:------------------|------------:|------:|-----------:|------------:|--------------:|--------------:|---------:|--------------------:|-----------------:|
| lr      | none       | validation_f1     |        0.21 | 45895 |   0.770411 |    0.357916 |      0.631287 |      0.795529 | 0.456828 |            0.713408 |         0.286592 |
| lr      | none       | default           |        0.5  | 45895 |   0.850005 |    0.534143 |      0.150449 |      0.976309 | 0.234771 |            0.563379 |         0.436621 |
| lr      | weight     | validation_f1     |        0.59 | 45895 |   0.76638  |    0.354613 |      0.643396 |      0.788584 | 0.457224 |            0.71599  |         0.28401  |
| lr      | weight     | default           |        0.5  | 45895 |   0.713367 |    0.317836 |      0.762644 |      0.704471 | 0.448682 |            0.733557 |         0.266443 |
| lr      | under      | validation_f1     |        0.6  | 45895 |   0.771936 |    0.359701 |      0.629719 |      0.797613 | 0.457865 |            0.713666 |         0.286334 |
| lr      | under      | default           |        0.5  | 45895 |   0.713956 |    0.318239 |      0.761932 |      0.705294 | 0.448959 |            0.733613 |         0.266387 |
| lr      | smote      | validation_f1     |        0.57 | 45895 |   0.753873 |    0.344529 |      0.675167 |      0.768083 | 0.456243 |            0.721625 |         0.278375 |
| lr      | smote      | default           |        0.5  | 45895 |   0.71352  |    0.316903 |      0.755663 |      0.705911 | 0.44654  |            0.730787 |         0.269213 |
| tree    | none       | validation_f1     |        0.19 | 45895 |   0.773113 |    0.36003  |      0.621883 |      0.800417 | 0.456041 |            0.71115  |         0.28885  |
| tree    | none       | default           |        0.5  | 45895 |   0.850986 |    0.553957 |      0.131643 |      0.980862 | 0.212732 |            0.556252 |         0.443748 |
| xgb     | none       | validation_f1     |        0.25 | 45895 |   0.797908 |    0.39304  |      0.59054  |      0.835348 | 0.471961 |            0.712944 |         0.287056 |
| xgb     | none       | default           |        0.5  | 45895 |   0.853971 |    0.577506 |      0.168258 |      0.977775 | 0.260591 |            0.573017 |         0.426983 |
| xgb     | weight     | validation_f1     |        0.6  | 45895 |   0.772699 |    0.365471 |      0.660493 |      0.792957 | 0.470564 |            0.726725 |         0.273275 |
| xgb     | weight     | default           |        0.5  | 45895 |   0.70853  |    0.317655 |      0.789001 |      0.694001 | 0.452951 |            0.741501 |         0.258499 |
| xgb     | under      | validation_f1     |        0.64 | 45895 |   0.790086 |    0.382914 |      0.609204 |      0.822744 | 0.470252 |            0.715974 |         0.284026 |
| xgb     | under      | default           |        0.5  | 45895 |   0.7067   |    0.316885 |      0.79413  |      0.690915 | 0.453005 |            0.742522 |         0.257478 |
| xgb     | smote      | validation_f1     |        0.27 | 45895 |   0.786164 |    0.376644 |      0.607921 |      0.818346 | 0.465119 |            0.713133 |         0.286867 |
| xgb     | smote      | default           |        0.5  | 45895 |   0.852424 |    0.545827 |      0.208719 |      0.968644 | 0.301968 |            0.588682 |         0.411318 |
| lgb     | none       | validation_f1     |        0.21 | 45895 |   0.769822 |    0.362778 |      0.667616 |      0.788276 | 0.470104 |            0.727946 |         0.272054 |
| lgb     | none       | default           |        0.5  | 45895 |   0.854516 |    0.586103 |      0.165836 |      0.978856 | 0.258523 |            0.572346 |         0.427654 |
| rf      | none       | validation_f1     |        0.25 | 45895 |   0.798714 |    0.392626 |      0.578003 |      0.838564 | 0.467612 |            0.708283 |         0.291717 |
| rf      | none       | default           |        0.5  | 45895 |   0.85384  |    0.623904 |      0.111554 |      0.987859 | 0.189268 |            0.549707 |         0.450293 |
| mlp     | none       | validation_f1     |        0.24 | 45895 |   0.787384 |    0.37935  |      0.613478 |      0.818783 | 0.468808 |            0.71613  |         0.28387  |
| mlp     | none       | default           |        0.5  | 45895 |   0.853426 |    0.564889 |      0.18108  |      0.974817 | 0.274247 |            0.577949 |         0.422051 |
| stack   | none       | validation_f1     |        0.18 | 45895 |   0.786927 |    0.380643 |      0.627012 |      0.815799 | 0.47371  |            0.721406 |         0.278594 |
| stack   | none       | default           |        0.5  | 45895 |   0.852903 |    0.548763 |      0.214845 |      0.968104 | 0.308795 |            0.591475 |         0.408525 |

[Source data](outputs/runs/historical/fe25f3904285-bf24305f/historical_metrics.csv)

### Survey cohort flow

|   year |    raw |   shared_geography |   retained |   positive |   states |
|-------:|-------:|-------------------:|-----------:|-----------:|---------:|
|   2015 | 441456 |             408371 |     402780 |      58880 |       48 |
|   2019 | 418268 |             395230 |     388109 |      61433 |       48 |
|   2023 | 433323 |             415778 |     407605 |      66189 |       48 |

[Source data](outputs/runs/data-integrity/c252aae12a43-3f738a5a/cohort_flow.csv)

### Calibration selection

| architecture   | family   |   oof_log_loss | selected   |
|:---------------|:---------|---------------:|:-----------|
| xgb            | identity |       0.343525 | True       |
| xgb            | sigmoid  |       0.351392 | False      |
| xgb            | isotonic |       0.344699 | False      |
| lr             | identity |       0.35322  | False      |
| lr             | sigmoid  |       0.366075 | False      |
| lr             | isotonic |       0.350706 | True       |
| lgb            | identity |       0.343836 | True       |
| lgb            | sigmoid  |       0.351526 | False      |
| lgb            | isotonic |       0.345034 | False      |

[Source data](outputs/runs/train/b3a030d81ee0-8f51fe81/calibration_selection.csv)

### Calibration on the policy sample

| family   | domain   | group   |      n |    brier |   log_loss |         ece |   occupied_bins |   joint_intercept |   joint_slope |   unique_scores |   roc_auc |
|:---------|:---------|:--------|-------:|---------:|-----------:|------------:|----------------:|------------------:|--------------:|----------------:|----------:|
| identity | all      | all     | 237266 | 0.107674 |   0.345625 | 0.000568641 |               8 |       -0.00642255 |      0.995543 |           29267 |  0.803263 |
| sigmoid  | all      | all     | 237266 | 0.109115 |   0.354005 | 0.0271746   |               9 |        0.0102291  |      1.01076  |           29267 |  0.803263 |
| isotonic | all      | all     | 237266 | 0.107771 |   0.347223 | 0.00373021  |              10 |       -0.0557401  |      0.958656 |             117 |  0.803059 |

[Source data](outputs/runs/calibration/7efeb0e0d7bf-ef578206/calibration_diagnostics.csv)

### Feature availability

| feature_set            | features                                                   | status                |    lower |    upper |       gap |
|:-----------------------|:-----------------------------------------------------------|:----------------------|---------:|---------:|----------:|
| with_comorbidities     | age, bmi, general_health, exercise, smoking, heart, stroke | certified feasibility | 0.318715 | 0.345165 | 0.0264504 |
| without_comorbidities  | age, bmi, general_health, exercise, smoking                | certified feasibility | 0.322194 | 0.348652 | 0.0264587 |
| without_general_health | age, bmi, exercise, smoking                                | certified feasibility | 0.362549 | 0.390414 | 0.0278641 |

[Source data](outputs/runs/feature-sensitivity/1b5bd728d56d-5f9f3689/feature_sensitivity.csv)

### Stratified survey comorbidity association

|   year |      n |   gamma_status |   association_ratio |   log_ratio_se |      lower |      upper | variance_status                                     |   condition_number |
|-------:|-------:|---------------:|--------------------:|---------------:|-----------:|-----------:|:----------------------------------------------------|-------------------:|
|   2015 | 340969 |      -0.333376 |            0.716501 |       0.079378 |   0.613266 |   0.837114 | stratified PSU linearization                        |            194.395 |
|   2019 | 340284 |      -0.277391 |            0.757758 |     nan        | nan        | nan        | Singleton design stratum needs documented treatment |            172.149 |

[Source data](outputs/runs/survey-joint/3883e0144297-befe656c/survey_joint_associations.csv)

### Held-out internal contrasts

|     D_Se |   D_Se_lower |   D_Se_upper |       D_Sp |   D_Sp_lower |   D_Sp_upper | meets_endpoint   |
|---------:|-------------:|-------------:|-----------:|-------------:|-------------:|:-----------------|
| 0.478337 |     0.404151 |     0.543888 | 0.00225171 |   -0.0021369 |   0.00664002 | True             |

[Source data](outputs/runs/internal/cc9e3c3ad15b-69562642/primary_contrasts.csv)

### Constraint ablations

| policy                        | status     |   objective | indices        |
|:------------------------------|:-----------|------------:|:---------------|
| B5 empirical constrained      | optimal    |    0.334902 | (50, 215, 237) |
| B6 conservative shared        | infeasible |  nan        | nan            |
| B7 conservative grouped       | optimal    |    0.348652 | (35, 175, 227) |
| No sensitivity floor          | optimal    |    0.348652 | (35, 175, 227) |
| No specificity floor          | optimal    |    0.348652 | (35, 175, 227) |
| No disparity cap              | optimal    |    0.347206 | (35, 218, 223) |
| No regularization             | optimal    |    0.340243 | (29, 125, 237) |
| Single development domain 0   | optimal    |    0.339522 | (39, 186, 229) |
| Single development domain 1   | optimal    |    0.348009 | (35, 195, 237) |
| Raw score same numerical grid | optimal    |    0.348652 | (35, 175, 227) |

[Source data](outputs/runs/ablation/6cd025abc666-d0850e64/ablations.csv)

### Historical explanation agreement

|   spearman |   kendall |   jaccard |
|-----------:|----------:|----------:|
|   0.949351 |  0.819048 |         1 |

[Source data](outputs/runs/explain/07f08f000309-0355cf9b/stability.csv)

### Comorbidity associations

| outcome              | estimate   |   odds_ratio |   lower |   upper |   pearson_p |
|:---------------------|:-----------|-------------:|--------:|--------:|------------:|
| HeartDiseaseorAttack | crude      |      3.24672 | 3.15109 | 3.34525 |           0 |
| HeartDiseaseorAttack | adjusted   |      1.78197 | 1.72403 | 1.84186 |           0 |
| Stroke               | crude      |      2.74188 | 2.62602 | 2.86286 |           0 |
| Stroke               | adjusted   |      1.68633 | 1.60966 | 1.76664 |           0 |

[Source data](outputs/runs/comorbidity/29b874963abf-03007634/marginal_associations.csv)

### Joint standardized prevalence

|   status |      p00 |       p10 |       p01 |       p11 |     heart |    stroke |
|---------:|---------:|----------:|----------:|----------:|----------:|----------:|
|        0 | 0.882893 | 0.0776445 | 0.0257373 | 0.0137249 | 0.0913693 | 0.0394621 |
|        1 | 0.819958 | 0.116619  | 0.0364856 | 0.0269372 | 0.143556  | 0.0634228 |

[Source data](outputs/runs/comorbidity/29b874963abf-03007634/standardized.csv)

### benchmark

|   E |   G |    K | solver      |     median |        min |         max |   count |
|----:|----:|-----:|:------------|-----------:|-----------:|------------:|--------:|
|   1 |   2 |   21 | LP          | 0.00751653 | 0.00700209 |  0.00831102 |       5 |
|   1 |   2 |   21 | MILP        | 0.00365804 | 0.00357953 |  0.0043334  |       5 |
|   1 |   2 |   21 | cut         | 0.00121446 | 0.00113645 |  0.00129519 |       5 |
|   1 |   2 |   21 | enumeration | 0.0144325  | 0.0139157  |  0.021729   |       5 |
|   1 |   2 |  101 | LP          | 0.0334715  | 0.0312148  |  0.0379963  |       5 |
|   1 |   2 |  101 | MILP        | 0.0166181  | 0.0160832  |  0.0172232  |       5 |
|   1 |   2 |  101 | cut         | 0.00817623 | 0.00787892 |  0.011274   |       5 |
|   1 |   2 |  101 | enumeration | 0.467283   | 0.430397   |  0.468952   |       5 |
|   1 |   2 |  501 | LP          | 0.197313   | 0.174808   |  0.226855   |       5 |
|   1 |   2 |  501 | MILP        | 0.271335   | 0.258022   |  0.33874    |       5 |
|   1 |   2 |  501 | cut         | 0.139599   | 0.131608   |  0.242969   |       5 |
|   1 |   2 | 1001 | LP          | 0.133359   | 0.105987   |  0.149851   |       5 |
|   1 |   2 | 1001 | MILP        | 1.34989    | 1.30196    |  1.41558    |       5 |
|   1 |   2 | 1001 | cut         | 0.10294    | 0.0760716  |  0.126083   |       5 |
|   1 |   3 |   21 | LP          | 0.00402342 | 0.00288167 |  0.00423555 |       5 |
|   1 |   3 |   21 | MILP        | 0.00594695 | 0.00435135 |  0.00695717 |       5 |
|   1 |   3 |   21 | cut         | 0.00128278 | 0.00104154 |  0.00135232 |       5 |
|   1 |   3 |   21 | enumeration | 0.431003   | 0.356143   |  0.454602   |       5 |
|   1 |   3 |  101 | LP          | 0.00666194 | 0.0061957  |  0.0190254  |       5 |
|   1 |   3 |  101 | MILP        | 0.0316895  | 0.0313856  |  0.0371757  |       5 |
|   1 |   3 |  101 | cut         | 0.00379115 | 0.00329481 |  0.00405195 |       5 |
|   1 |   3 |  501 | LP          | 0.179223   | 0.143866   |  0.195923   |       5 |
|   1 |   3 |  501 | MILP        | 0.596573   | 0.557118   |  0.653961   |       5 |
|   1 |   3 |  501 | cut         | 0.160497   | 0.141973   |  0.312247   |       5 |
|   1 |   3 | 1001 | LP          | 0.415132   | 0.316384   |  0.486302   |       5 |
|   1 |   3 | 1001 | MILP        | 2.99916    | 2.75991    |  3.17936    |       5 |
|   1 |   3 | 1001 | cut         | 0.324598   | 0.288501   |  0.329892   |       5 |
|   1 |   6 |   21 | LP          | 0.00693449 | 0.00640412 |  0.0279936  |       5 |
|   1 |   6 |   21 | MILP        | 0.0152249  | 0.0145621  |  0.0162078  |       5 |
|   1 |   6 |   21 | cut         | 0.00384708 | 0.00322633 |  0.0040563  |       5 |
|   1 |   6 |  101 | LP          | 0.0444945  | 0.0414056  |  0.0520815  |       5 |
|   1 |   6 |  101 | MILP        | 0.114379   | 0.112247   |  0.133369   |       5 |
|   1 |   6 |  101 | cut         | 0.0388747  | 0.0381423  |  0.140168   |       5 |
|   1 |   6 |  501 | LP          | 0.679806   | 0.618514   |  0.747953   |       5 |
|   1 |   6 |  501 | MILP        | 2.91647    | 2.7705     |  3.18568    |       5 |
|   1 |   6 |  501 | cut         | 1.01608    | 0.941288   |  1.12886    |       5 |
|   1 |   6 | 1001 | LP          | 1.43215    | 1.17689    |  1.68742    |       2 |
|   1 |   6 | 1001 | MILP        | 9.40228    | 8.17041    | 10.6341     |       2 |
|   1 |   6 | 1001 | cut         | 2.68527    | 2.68527    |  2.68527    |       1 |

[Source data](outputs/runs/benchmark/1bfcae3506bc-8d00c79b/benchmark_summary.csv)

### full_CDF

|     n |   alpha |   replications |   full_CDF_coverage |       mcse |    lower |    upper |
|------:|--------:|---------------:|--------------------:|-----------:|---------:|---------:|
|   100 |    0.01 |           1000 |               0.991 | 0.00298647 | 0.982984 | 0.995877 |
|   100 |    0.05 |           1000 |               0.949 | 0.00695694 | 0.933487 | 0.961795 |
|   100 |    0.1  |           1000 |               0.91  | 0.00904986 | 0.890533 | 0.92701  |
|   250 |    0.01 |           1000 |               0.991 | 0.00298647 | 0.982984 | 0.995877 |
|   250 |    0.05 |           1000 |               0.952 | 0.00675988 | 0.93686  | 0.9644   |
|   250 |    0.1  |           1000 |               0.911 | 0.00900439 | 0.891619 | 0.927918 |
|   500 |    0.01 |           1000 |               0.991 | 0.00298647 | 0.982984 | 0.995877 |
|   500 |    0.05 |           1000 |               0.964 | 0.00589101 | 0.950507 | 0.974661 |
|   500 |    0.1  |           1000 |               0.919 | 0.0086278  | 0.900328 | 0.935156 |
|  1000 |    0.01 |           1000 |               0.989 | 0.00329833 | 0.980403 | 0.994496 |
|  1000 |    0.05 |           1000 |               0.95  | 0.00689202 | 0.93461  | 0.962665 |
|  1000 |    0.1  |           1000 |               0.907 | 0.00918428 | 0.887281 | 0.924282 |
|  2000 |    0.01 |           1000 |               0.988 | 0.00344325 | 0.979132 | 0.993784 |
|  2000 |    0.05 |           1000 |               0.951 | 0.00682635 | 0.935734 | 0.963533 |
|  2000 |    0.1  |           1000 |               0.906 | 0.00922843 | 0.886198 | 0.923371 |
|  5000 |    0.01 |           1000 |               0.988 | 0.00344325 | 0.979132 | 0.993784 |
|  5000 |    0.05 |           1000 |               0.943 | 0.00733151 | 0.926777 | 0.956546 |
|  5000 |    0.1  |           1000 |               0.9   | 0.00948683 | 0.879712 | 0.917895 |
| 10000 |    0.01 |           1000 |               0.994 | 0.00244213 | 0.986987 | 0.997795 |
| 10000 |    0.05 |           1000 |               0.952 | 0.00675988 | 0.93686  | 0.9644   |
| 10000 |    0.1  |           1000 |               0.903 | 0.00935901 | 0.882952 | 0.920636 |

[Source data](outputs/runs/full-cdf/3765f4f0db45-87d76431/full_cdf_coverage.csv)

### historical_comparison

| configuration   | model               | metric    |   reported |   computed |   absolute_discrepancy |   relative_discrepancy | status                             | interpretation                                                          |
|:----------------|:--------------------|:----------|-----------:|-----------:|-----------------------:|-----------------------:|:-----------------------------------|:------------------------------------------------------------------------|
| initial         | Logistic Regression | Accuracy  |     0.7693 | nan        |          nan           |          nan           | original configuration unspecified | Reported only                                                           |
| initial         | Logistic Regression | Precision |     0.3602 | nan        |          nan           |          nan           | original configuration unspecified | Reported only                                                           |
| initial         | Logistic Regression | Recall    |     0.6548 | nan        |          nan           |          nan           | original configuration unspecified | Reported only                                                           |
| initial         | Logistic Regression | F1-score  |     0.4648 | nan        |          nan           |          nan           | original configuration unspecified | Reported only                                                           |
| initial         | Logistic Regression | ROC-AUC   |     0.8106 | nan        |          nan           |          nan           | original configuration unspecified | Reported only                                                           |
| initial         | Logistic Regression | PR-AUC    |     0.4121 | nan        |          nan           |          nan           | original configuration unspecified | Reported only                                                           |
| initial         | Decision Tree       | Accuracy  |     0.7718 | nan        |          nan           |          nan           | original configuration unspecified | Reported only                                                           |
| initial         | Decision Tree       | Precision |     0.3596 | nan        |          nan           |          nan           | original configuration unspecified | Reported only                                                           |
| initial         | Decision Tree       | Recall    |     0.6297 | nan        |          nan           |          nan           | original configuration unspecified | Reported only                                                           |
| initial         | Decision Tree       | F1-score  |     0.4577 | nan        |          nan           |          nan           | original configuration unspecified | Reported only                                                           |
| initial         | Decision Tree       | ROC-AUC   |     0.7997 | nan        |          nan           |          nan           | original configuration unspecified | Reported only                                                           |
| initial         | Decision Tree       | PR-AUC    |     0.416  | nan        |          nan           |          nan           | original configuration unspecified | Reported only                                                           |
| initial         | Random Forest       | Accuracy  |     0.7925 | nan        |          nan           |          nan           | original configuration unspecified | Reported only                                                           |
| initial         | Random Forest       | Precision |     0.3847 | nan        |          nan           |          nan           | original configuration unspecified | Reported only                                                           |
| initial         | Random Forest       | Recall    |     0.5947 | nan        |          nan           |          nan           | original configuration unspecified | Reported only                                                           |
| initial         | Random Forest       | F1-score  |     0.4672 | nan        |          nan           |          nan           | original configuration unspecified | Reported only                                                           |
| initial         | Random Forest       | ROC-AUC   |     0.8118 | nan        |          nan           |          nan           | original configuration unspecified | Reported only                                                           |
| initial         | Random Forest       | PR-AUC    |     0.4303 | nan        |          nan           |          nan           | original configuration unspecified | Reported only                                                           |
| initial         | XGBoost             | Accuracy  |     0.7921 | nan        |          nan           |          nan           | original configuration unspecified | Reported only                                                           |
| initial         | XGBoost             | Precision |     0.3873 | nan        |          nan           |          nan           | original configuration unspecified | Reported only                                                           |
| initial         | XGBoost             | Recall    |     0.6182 | nan        |          nan           |          nan           | original configuration unspecified | Reported only                                                           |
| initial         | XGBoost             | F1-score  |     0.4763 | nan        |          nan           |          nan           | original configuration unspecified | Reported only                                                           |
| initial         | XGBoost             | ROC-AUC   |     0.82   | nan        |          nan           |          nan           | original configuration unspecified | Reported only                                                           |
| initial         | XGBoost             | PR-AUC    |     0.4485 | nan        |          nan           |          nan           | original configuration unspecified | Reported only                                                           |
| initial         | Hybrid Stacking     | Accuracy  |     0.7898 | nan        |          nan           |          nan           | original configuration unspecified | Reported only                                                           |
| initial         | Hybrid Stacking     | Precision |     0.3827 | nan        |          nan           |          nan           | original configuration unspecified | Reported only                                                           |
| initial         | Hybrid Stacking     | Recall    |     0.6103 | nan        |          nan           |          nan           | original configuration unspecified | Reported only                                                           |
| initial         | Hybrid Stacking     | F1-score  |     0.4704 | nan        |          nan           |          nan           | original configuration unspecified | Reported only                                                           |
| initial         | Hybrid Stacking     | ROC-AUC   |     0.8165 | nan        |          nan           |          nan           | original configuration unspecified | Reported only                                                           |
| initial         | Hybrid Stacking     | PR-AUC    |     0.4416 | nan        |          nan           |          nan           | original configuration unspecified | Reported only                                                           |
| extended        | Logistic Regression | Thr.      |     0.21   |   0.21     |            8.32667e-17 |            3.96508e-16 | computed                           | Split order, PR integration and historical software versions unresolved |
| extended        | Logistic Regression | Accuracy  |     0.7753 |   0.770411 |            0.00488928  |            0.00630631  | computed                           | Split order, PR integration and historical software versions unresolved |
| extended        | Logistic Regression | Precision |     0.3661 |   0.357916 |            0.00818401  |            0.0223546   | computed                           | Split order, PR integration and historical software versions unresolved |
| extended        | Logistic Regression | Recall    |     0.6413 |   0.631287 |            0.0100135   |            0.0156144   | computed                           | Split order, PR integration and historical software versions unresolved |
| extended        | Logistic Regression | F1-score  |     0.4661 |   0.456828 |            0.00927233  |            0.0198934   | computed                           | Split order, PR integration and historical software versions unresolved |
| extended        | Logistic Regression | ROC-AUC   |     0.8103 |   0.80697  |            0.00333031  |            0.00410998  | computed                           | Split order, PR integration and historical software versions unresolved |
| extended        | Logistic Regression | PR-AUC    |     0.4141 |   0.408045 |            0.00605484  |            0.0146217   | computed                           | Split order, PR integration and historical software versions unresolved |
| extended        | Decision Tree       | Thr.      |     0.22   |   0.19     |            0.03        |            0.136364    | computed                           | Split order, PR integration and historical software versions unresolved |
| extended        | Decision Tree       | Accuracy  |     0.7861 |   0.773113 |            0.0129875   |            0.0165214   | computed                           | Split order, PR integration and historical software versions unresolved |
| extended        | Decision Tree       | Precision |     0.3739 |   0.36003  |            0.0138703   |            0.0370963   | computed                           | Split order, PR integration and historical software versions unresolved |
| extended        | Decision Tree       | Recall    |     0.5911 |   0.621883 |            0.0307835   |            0.0520783   | computed                           | Split order, PR integration and historical software versions unresolved |
| extended        | Decision Tree       | F1-score  |     0.4581 |   0.456041 |            0.00205863  |            0.00449384  | computed                           | Split order, PR integration and historical software versions unresolved |
| extended        | Decision Tree       | ROC-AUC   |     0.8001 |   0.795999 |            0.00410103  |            0.00512565  | computed                           | Split order, PR integration and historical software versions unresolved |
| extended        | Decision Tree       | PR-AUC    |     0.4075 |   0.397924 |            0.00957554  |            0.0234982   | computed                           | Split order, PR integration and historical software versions unresolved |
| extended        | Random Forest       | Thr.      |     0.23   |   0.25     |            0.02        |            0.0869565   | computed                           | Split order, PR integration and historical software versions unresolved |
| extended        | Random Forest       | Accuracy  |     0.7841 |   0.798714 |            0.0146145   |            0.0186385   | computed                           | Split order, PR integration and historical software versions unresolved |
| extended        | Random Forest       | Precision |     0.3778 |   0.392626 |            0.0148256   |            0.0392418   | computed                           | Split order, PR integration and historical software versions unresolved |
| extended        | Random Forest       | Recall    |     0.6357 |   0.578003 |            0.0576974   |            0.0907621   | computed                           | Split order, PR integration and historical software versions unresolved |
| extended        | Random Forest       | F1-score  |     0.4739 |   0.467612 |            0.0062882   |            0.013269    | computed                           | Split order, PR integration and historical software versions unresolved |
| extended        | Random Forest       | ROC-AUC   |     0.8159 |   0.812201 |            0.00369894  |            0.00453357  | computed                           | Split order, PR integration and historical software versions unresolved |
| extended        | Random Forest       | PR-AUC    |     0.4415 |   0.432378 |            0.00912176  |            0.0206608   | computed                           | Split order, PR integration and historical software versions unresolved |
| extended        | XGBoost             | Thr.      |     0.24   |   0.25     |            0.01        |            0.0416667   | computed                           | Split order, PR integration and historical software versions unresolved |
| extended        | XGBoost             | Accuracy  |     0.7915 |   0.797908 |            0.00640827  |            0.00809636  | computed                           | Split order, PR integration and historical software versions unresolved |
| extended        | XGBoost             | Precision |     0.3873 |   0.39304  |            0.00574002  |            0.0148206   | computed                           | Split order, PR integration and historical software versions unresolved |
| extended        | XGBoost             | Recall    |     0.6237 |   0.59054  |            0.03316     |            0.0531666   | computed                           | Split order, PR integration and historical software versions unresolved |
| extended        | XGBoost             | F1-score  |     0.4779 |   0.471961 |            0.00593871  |            0.0124267   | computed                           | Split order, PR integration and historical software versions unresolved |
| extended        | XGBoost             | ROC-AUC   |     0.8194 |   0.816686 |            0.00271415  |            0.00331236  | computed                           | Split order, PR integration and historical software versions unresolved |
| extended        | XGBoost             | PR-AUC    |     0.447  |   0.437327 |            0.00967323  |            0.0216403   | computed                           | Split order, PR integration and historical software versions unresolved |
| extended        | Hybrid Stacking     | Thr.      |     0.18   |   0.18     |            0           |            0           | computed                           | Split order, PR integration and historical software versions unresolved |
| extended        | Hybrid Stacking     | Accuracy  |     0.7857 |   0.786927 |            0.00122668  |            0.00156126  | computed                           | Split order, PR integration and historical software versions unresolved |
| extended        | Hybrid Stacking     | Precision |     0.3808 |   0.380643 |            0.000156513 |            0.00041101  | computed                           | Split order, PR integration and historical software versions unresolved |
| extended        | Hybrid Stacking     | Recall    |     0.641  |   0.627012 |            0.0139876   |            0.0218215   | computed                           | Split order, PR integration and historical software versions unresolved |
| extended        | Hybrid Stacking     | F1-score  |     0.4777 |   0.47371  |            0.0039903   |            0.00835314  | computed                           | Split order, PR integration and historical software versions unresolved |
| extended        | Hybrid Stacking     | ROC-AUC   |     0.8194 |   0.816235 |            0.00316451  |            0.00386198  | computed                           | Split order, PR integration and historical software versions unresolved |
| extended        | Hybrid Stacking     | PR-AUC    |     0.4473 |   0.437814 |            0.00948556  |            0.0212063   | computed                           | Split order, PR integration and historical software versions unresolved |
| extended        | LightGBM            | Thr.      |     0.25   |   0.21     |            0.04        |            0.16        | computed                           | Split order, PR integration and historical software versions unresolved |
| extended        | LightGBM            | Accuracy  |     0.7967 |   0.769822 |            0.0268776   |            0.0337361   | computed                           | Split order, PR integration and historical software versions unresolved |
| extended        | LightGBM            | Precision |     0.3933 |   0.362778 |            0.0305223   |            0.0776056   | computed                           | Split order, PR integration and historical software versions unresolved |
| extended        | LightGBM            | Recall    |     0.6069 |   0.667616 |            0.0607165   |            0.100044    | computed                           | Split order, PR integration and historical software versions unresolved |
| extended        | LightGBM            | F1-score  |     0.4773 |   0.470104 |            0.00719567  |            0.0150758   | computed                           | Split order, PR integration and historical software versions unresolved |
| extended        | LightGBM            | ROC-AUC   |     0.8185 |   0.815161 |            0.00333887  |            0.00407926  | computed                           | Split order, PR integration and historical software versions unresolved |
| extended        | LightGBM            | PR-AUC    |     0.4445 |   0.43389  |            0.0106104   |            0.0238704   | computed                           | Split order, PR integration and historical software versions unresolved |
| extended        | MLP                 | Thr.      |     0.24   |   0.24     |            0           |            0           | computed                           | Split order, PR integration and historical software versions unresolved |
| extended        | MLP                 | Accuracy  |     0.7823 |   0.787384 |            0.00508425  |            0.0064991   | computed                           | Split order, PR integration and historical software versions unresolved |
| extended        | MLP                 | Precision |     0.375  |   0.37935  |            0.00434984  |            0.0115996   | computed                           | Split order, PR integration and historical software versions unresolved |
| extended        | MLP                 | Recall    |     0.6347 |   0.613478 |            0.0212223   |            0.0334367   | computed                           | Split order, PR integration and historical software versions unresolved |
| extended        | MLP                 | F1-score  |     0.4714 |   0.468808 |            0.00259216  |            0.00549886  | computed                           | Split order, PR integration and historical software versions unresolved |
| extended        | MLP                 | ROC-AUC   |     0.8169 |   0.812832 |            0.00406807  |            0.00497988  | computed                           | Split order, PR integration and historical software versions unresolved |
| extended        | MLP                 | PR-AUC    |     0.4379 |   0.428167 |            0.00973283  |            0.0222261   | computed                           | Split order, PR integration and historical software versions unresolved |

[Source data](outputs/runs/manuscript-tables/2383e92d90f1-8a970950/historical_comparison.csv)

### response_crosswalk

|   Diabetes_012 |    0.0 |   1.0 |
|---------------:|-------:|------:|
|              0 | 213703 |     0 |
|              1 |   4631 |     0 |
|              2 |      0 | 35346 |

[Source data](outputs/runs/historical/fe25f3904285-bf24305f/response_crosswalk.csv)

## Scientific figure atlas

Each figure has a numerical source CSV, manifest, caption, PDF, SVG, PNG and LaTeX insertion snippet. Figure 15 is reserved for the external validation experiment.

### Figure 01 · E03–E08

Independent analytical partitions and the threshold selection procedure.

Classification — Analytical mathematical result.

![Figure 01](outputs/runs/figures/40b9538a95a7-26cdd269/figure01.png)

[PDF](outputs/runs/figures/40b9538a95a7-26cdd269/figure01.pdf) · [SVG](outputs/runs/figures/40b9538a95a7-26cdd269/figure01.svg) · [Source CSV](outputs/runs/figures/40b9538a95a7-26cdd269/figure01.csv) · [Manifest](outputs/runs/figures/40b9538a95a7-26cdd269/figure01.json)

### Figure 02 · E05/E09

Analytical sensitivity and specificity with simultaneous DKW envelopes centred on the population rates.

Classification — Analytical mathematical result.

![Figure 02](outputs/runs/figures/40b9538a95a7-26cdd269/figure02.png)

[PDF](outputs/runs/figures/40b9538a95a7-26cdd269/figure02.pdf) · [SVG](outputs/runs/figures/40b9538a95a7-26cdd269/figure02.svg) · [Source CSV](outputs/runs/figures/40b9538a95a7-26cdd269/figure02.csv) · [Manifest](outputs/runs/figures/40b9538a95a7-26cdd269/figure02.json)

### Figure 03 · E05/E09

All 441 deterministic threshold pairs. Filled blue points meet the population constraints. The star identifies the minimax optimum at the reference policy.

Classification — Synthetic numerical result.

![Figure 03](outputs/runs/figures/40b9538a95a7-26cdd269/figure03.png)

[PDF](outputs/runs/figures/40b9538a95a7-26cdd269/figure03.pdf) · [SVG](outputs/runs/figures/40b9538a95a7-26cdd269/figure03.svg) · [Source CSV](outputs/runs/figures/40b9538a95a7-26cdd269/figure03.csv) · [Manifest](outputs/runs/figures/40b9538a95a7-26cdd269/figure03.json)

### Figure 04 · E05/E09

Sufficient balanced stratum sample sizes as a function of feasibility margin and group count for two domains.

Classification — Analytical mathematical result.

![Figure 04](outputs/runs/figures/40b9538a95a7-26cdd269/figure04.png)

[PDF](outputs/runs/figures/40b9538a95a7-26cdd269/figure04.pdf) · [SVG](outputs/runs/figures/40b9538a95a7-26cdd269/figure04.svg) · [Source CSV](outputs/runs/figures/40b9538a95a7-26cdd269/figure04.csv) · [Manifest](outputs/runs/figures/40b9538a95a7-26cdd269/figure04.json)

### Figure 05 · E05/E09

Two-sided objective enclosure under prescribed radii. The upper curve ends when the conservative feasible set becomes empty.

Classification — Analytical mathematical result.

![Figure 05](outputs/runs/figures/40b9538a95a7-26cdd269/figure05.png)

[PDF](outputs/runs/figures/40b9538a95a7-26cdd269/figure05.pdf) · [SVG](outputs/runs/figures/40b9538a95a7-26cdd269/figure05.svg) · [Source CSV](outputs/runs/figures/40b9538a95a7-26cdd269/figure05.csv) · [Manifest](outputs/runs/figures/40b9538a95a7-26cdd269/figure05.json)

### Figure 06 · E05/E09

Analytical prevalence shift at the operating point given in the configuration. Sensitivity, specificity and their mean remain fixed.

Classification — Analytical mathematical result.

![Figure 06](outputs/runs/figures/40b9538a95a7-26cdd269/figure06.png)

[PDF](outputs/runs/figures/40b9538a95a7-26cdd269/figure06.pdf) · [SVG](outputs/runs/figures/40b9538a95a7-26cdd269/figure06.svg) · [Source CSV](outputs/runs/figures/40b9538a95a7-26cdd269/figure06.csv) · [Manifest](outputs/runs/figures/40b9538a95a7-26cdd269/figure06.json)

### Figure 07 · E01

Historical held-out discrimination using the recorded binary response.

Classification — Newly computed empirical result.

![Figure 07](outputs/runs/figures/40b9538a95a7-26cdd269/figure07.png)

[PDF](outputs/runs/figures/40b9538a95a7-26cdd269/figure07.pdf) · [SVG](outputs/runs/figures/40b9538a95a7-26cdd269/figure07.svg) · [Source CSV](outputs/runs/figures/40b9538a95a7-26cdd269/figure07.csv) · [Manifest](outputs/runs/figures/40b9538a95a7-26cdd269/figure07.json)

### Figure 08 · E04

Reliability and score-bin mass on the policy partition. Bins have width 0.1.

Classification — Newly computed empirical result.

![Figure 08](outputs/runs/figures/40b9538a95a7-26cdd269/figure08.png)

[PDF](outputs/runs/figures/40b9538a95a7-26cdd269/figure08.pdf) · [SVG](outputs/runs/figures/40b9538a95a7-26cdd269/figure08.svg) · [Source CSV](outputs/runs/figures/40b9538a95a7-26cdd269/figure08.csv) · [Manifest](outputs/runs/figures/40b9538a95a7-26cdd269/figure08.json)

### Figure 09 · E05

Sensitivity (blue) and specificity (orange) on the policy partition with working-model DKW bands, floors and selected thresholds.

Classification — Newly computed empirical result.

![Figure 09](outputs/runs/figures/40b9538a95a7-26cdd269/figure09.png)

[PDF](outputs/runs/figures/40b9538a95a7-26cdd269/figure09.pdf) · [SVG](outputs/runs/figures/40b9538a95a7-26cdd269/figure09.svg) · [Source CSV](outputs/runs/figures/40b9538a95a7-26cdd269/figure09.csv) · [Manifest](outputs/runs/figures/40b9538a95a7-26cdd269/figure09.json)

### Figure 10 · E05/E09

Operating points for the evaluated baselines. Colour indicates sensitivity disparity. Points describe this policy set only.

Classification — Newly computed empirical result.

![Figure 10](outputs/runs/figures/40b9538a95a7-26cdd269/figure10.png)

[PDF](outputs/runs/figures/40b9538a95a7-26cdd269/figure10.pdf) · [SVG](outputs/runs/figures/40b9538a95a7-26cdd269/figure10.svg) · [Source CSV](outputs/runs/figures/40b9538a95a7-26cdd269/figure10.csv) · [Manifest](outputs/runs/figures/40b9538a95a7-26cdd269/figure10.json)

### Figure 11 · E08

Internal subgroup sensitivities with simultaneous Clopper–Pearson intervals from the allocated sensitivity error budget.

Classification — Newly computed empirical result.

![Figure 11](outputs/runs/figures/40b9538a95a7-26cdd269/figure11.png)

[PDF](outputs/runs/figures/40b9538a95a7-26cdd269/figure11.pdf) · [SVG](outputs/runs/figures/40b9538a95a7-26cdd269/figure11.svg) · [Source CSV](outputs/runs/figures/40b9538a95a7-26cdd269/figure11.csv) · [Manifest](outputs/runs/figures/40b9538a95a7-26cdd269/figure11.json)

### Figure 12 · E06

Principal beta-law simulation at nominal failure probability 0.05. Bands give pointwise exact binomial intervals for event frequencies.

Classification — Monte Carlo simulation result.

![Figure 12](outputs/runs/figures/40b9538a95a7-26cdd269/figure12.png)

[PDF](outputs/runs/figures/40b9538a95a7-26cdd269/figure12.pdf) · [SVG](outputs/runs/figures/40b9538a95a7-26cdd269/figure12.svg) · [Source CSV](outputs/runs/figures/40b9538a95a7-26cdd269/figure12.csv) · [Manifest](outputs/runs/figures/40b9538a95a7-26cdd269/figure12.json)

### Figure 13 · E07

Completed one-domain two-group benchmarks. RSS is the process-lifetime high-water mark and includes earlier allocations. Counts refer to the largest solved closure subproblem.

Classification — Synthetic numerical result.

![Figure 13](outputs/runs/figures/40b9538a95a7-26cdd269/figure13.png)

[PDF](outputs/runs/figures/40b9538a95a7-26cdd269/figure13.pdf) · [SVG](outputs/runs/figures/40b9538a95a7-26cdd269/figure13.svg) · [Source CSV](outputs/runs/figures/40b9538a95a7-26cdd269/figure13.csv) · [Manifest](outputs/runs/figures/40b9538a95a7-26cdd269/figure13.json)

### Figure 14 · E05

Empirical objective enclosure conditional on the simultaneous coverage event under the independent-sampling working model.

Classification — Newly computed empirical result.

![Figure 14](outputs/runs/figures/40b9538a95a7-26cdd269/figure14.png)

[PDF](outputs/runs/figures/40b9538a95a7-26cdd269/figure14.pdf) · [SVG](outputs/runs/figures/40b9538a95a7-26cdd269/figure14.svg) · [Source CSV](outputs/runs/figures/40b9538a95a7-26cdd269/figure14.csv) · [Manifest](outputs/runs/figures/40b9538a95a7-26cdd269/figure14.json)

### Figure 16 · E09

Policy-estimation ablations. Each objective uses the constraints and coefficients of its own configuration.

Classification — Newly computed empirical result.

![Figure 16](outputs/runs/figures/40b9538a95a7-26cdd269/figure16.png)

[PDF](outputs/runs/figures/40b9538a95a7-26cdd269/figure16.pdf) · [SVG](outputs/runs/figures/40b9538a95a7-26cdd269/figure16.svg) · [Source CSV](outputs/runs/figures/40b9538a95a7-26cdd269/figure16.csv) · [Manifest](outputs/runs/figures/40b9538a95a7-26cdd269/figure16.json)

### Figure 17 · E10

Historical attribution and permutation importance for seven leading features. The right panel shows the held-out fraction whose decision changes between group and matched thresholds.

Classification — Newly computed empirical result.

![Figure 17](outputs/runs/figures/40b9538a95a7-26cdd269/figure17.png)

[PDF](outputs/runs/figures/40b9538a95a7-26cdd269/figure17.pdf) · [SVG](outputs/runs/figures/40b9538a95a7-26cdd269/figure17.svg) · [Source CSV](outputs/runs/figures/40b9538a95a7-26cdd269/figure17.csv) · [Manifest](outputs/runs/figures/40b9538a95a7-26cdd269/figure17.json)

### Figure 18 · E11

Historical comorbidity associations and standardized probabilities. Joint cell labels give heart and stroke indicators in that order. The common reference is the full retained historical cohort.

Classification — Newly computed empirical result.

![Figure 18](outputs/runs/figures/40b9538a95a7-26cdd269/figure18.png)

[PDF](outputs/runs/figures/40b9538a95a7-26cdd269/figure18.pdf) · [SVG](outputs/runs/figures/40b9538a95a7-26cdd269/figure18.svg) · [Source CSV](outputs/runs/figures/40b9538a95a7-26cdd269/figure18.csv) · [Manifest](outputs/runs/figures/40b9538a95a7-26cdd269/figure18.json)

## Source organization

| Package or directory | Responsibility |
|---|---|
| `configs/` | Validated experiment settings, seeds, model search, harmonization and sensitivity choices |
| `src/data_engineering/` | Publisher acquisition, integrity checks, transformations and partitions |
| `src/historical_replication/` | Historical cohort and model experiment |
| `src/statistical_learning/` | Estimator pipelines, stacking and tuning |
| `src/calibration/` | Monotone calibrators and calibration diagnostics |
| `src/empirical_process/` | Conditional CDF and left-limit operating coefficients |
| `src/certification/` | DKW bands, feasible-set construction and objective enclosure |
| `src/decision_optimization/` | Enumeration, MILP, cumulative LP, closure, cut and parametric search |
| `src/statistical_inference/` | Paired metrics, multiple testing and survey covariance |
| `src/explainability/` | Historical attribution and importance |
| `src/comorbidity/` | Marginal and joint associations and optional R survey workflow |
| `src/ddtl/` | CLI, simulation, experiment orchestration, plotting, reporting and verification |
| `experiments/` | E01–E11 command notes and transcribed historical source tables |
| `tests/` | Numerical regression, edge-case and integration checks |
| `outputs/runs/` | Run-specific configurations, metadata, numerical outputs and figures |
| `outputs/reports/` | Research report and machine-readable manifest |
| `docs/` | Provenance, audit, status, limitations and reproduction instructions |

## Verification and research maintenance

The test suite exercises threshold ties, endpoint policies, empty strata, allocation validity, monotonic envelopes, feasible-set inclusion, synthetic regression targets, randomized solver equivalence, graph terminal conflicts, fractional LP recovery, joint likelihood derivatives, probability identities, grouped splits, calibration order preservation, paired inference, survey covariance, evaluation receipts and deterministic simulation.

The latest recorded suite passed 34 tests. The release verifier checks table references, figure source hashes, export presence, solver agreement and historical cohort counts. Fresh dependency installation and the smoke pipeline were also exercised. The GitHub workflow installs dependencies and runs lint, tests and smoke-scale execution. Its live status should be read from the Actions page.

Changes to scientific definitions should include a configuration change, mathematical audit entry, relevant behavior test and a new run. Preserve failed attempts and report the exact statistical denominator. A completed command establishes execution of its configured scope. It does not establish completion of every proposed publication experiment.

## Remaining scientific work


- The reconstructed IEEE manuscript and original execution script were unavailable. Exact historical row identities, PR-area convention, threshold increment, model-library versions, and the final reconstructed search spaces require confirmation.
- Historical reproduction and raw-survey development use different positive labels. Comparisons across those outcomes require explicit relabeling or separate interpretation.
- The development score uses five common covariates and independent row partitions within prespecified strata. The alternative feature sets and duplicate treatments are secondary investigations.
- Score independence and conditional sampling assumptions for DKW are not established by the complex BRFSS design. The reported objective interval is a working-model certificate.
- The 2023 performance endpoint is reserved. External generalization, external superiority, and manuscript Figure 15 have no measured result in this release.
- Survey-weighted prevalence is available. Some year-specific standard errors are unavailable because of singleton design strata. The unweighted primary performance intervals do not adjust for the survey and secondary analytical sampling designs.
- The joint historical interaction design and standardization reference are stated implementation choices. The optional R workflow has not been independently executed in this environment.
- The solver benchmark has a finite wall-clock budget. Its process peak RSS includes earlier allocations. The partial scaling results cannot establish universal solver superiority.
- The fitted estimators reflect the recorded editions of the libraries and the configured seeds. Byte-for-byte estimator persistence and identical timing across platforms are not expected.
- The current repository has no author-selected public software license. Source manuscripts and raw archive redistribution require their own permissions.

The development-year survey-weighted joint model uses a complete-case reference per year. Its 2019 association estimate has no design interval because the retained full design includes a singleton stratum. The corresponding 2015 interval uses stratified PSU linearization.


## Authorship, citation and licensing

The repository currently carries a licensing-status statement in `LICENSE`. The authors have yet to select a public software license. Dataset terms and manuscript permissions apply independently. Attribution for the corrected historical manuscript and the proposed extension is recorded at the beginning of this document.

For research reuse, record the repository URL, exact commit, configuration digest, dataset checksums, run identifier and the distinction between historical, synthetic, simulation and empirical findings. No publication DOI is assigned here. A formal article citation should be added when its bibliographic details have been verified.

The mathematical background includes the DKW–Massart concentration inequality, order-polytope integrality, minimum-weight closure via source–sink cut, paired DeLong inference, McNemar inference and survey linearization. The implementation exposes the formulas and their assumptions so that these connections can be inspected independently. Formal novelty and theorem attribution require a dedicated literature and manuscript review.
