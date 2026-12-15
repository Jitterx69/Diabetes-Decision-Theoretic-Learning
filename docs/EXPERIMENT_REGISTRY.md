# Experiment registry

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

## Output interpretation

The cohort crosswalk and historical comparison tables allow direct checks against the supplied manuscript. The primary developmental classifier is XGBoost. Model comparisons that reuse policy data do not receive a joint cross-model certificate. Conditional invalidity in E06 has the number of returned policies as its denominator. Zero observed events retain a positive upper confidence bound where defined.

## Failure and resumption records

An initial historical run and analytical run failed during LaTeX table export because Jinja2 was missing. The resolved dependency lock includes Jinja2; both experiments completed on rerun. An initial calibration diagnostic failed on a float32 endpoint during logit transformation. The corrected diagnostic converts metric inputs to float64, clips only for the logit, and reran. Failed run metadata remains available.

External evaluation requires the missing protocol decision. The `freeze` and `external` commands are described in the reproducibility guide. The optional R script requires an R installation and the survey package. The wall-clock-limited solver benchmark can resume as a separate run with a larger explicit budget. No external effect estimate, external performance figure or design-valid certification has been inferred from internal observations.
