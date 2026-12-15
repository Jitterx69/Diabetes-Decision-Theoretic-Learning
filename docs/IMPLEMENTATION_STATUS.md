# Implementation status

The historical data, raw-survey cohorts, empirical partitions, nine architecture runs, calibration, optimization, internal contrasts, survey analyses, Monte Carlo experiments and scientific figures have been executed. The report and manifest under `outputs/reports/` distinguish completed runs from failed attempts and unavailable measurements.

| Verification | Observed outcome |
|---|---|
| Deterministic beta fixture | 441 candidates. Population, inner and outer counts 37, 12 and 47. Four solver representations agree on all three optima. |
| Historical counts | All eight counts matched the corrected manuscript and directive. Model metrics vary with split identity and software configuration. |
| Simulation | 168,000 finite-grid replications across eight scenarios. At n = 2,000 and alpha = 0.05 the principal grid covered 982/1,000 times. A separate explicit-score full-CDF trial covered 951/1,000 times. |
| Solver scaling | 185 optimal publication-grid trials, one timeout, 1,414 budget exclusions in the measured 90-second run. |
| Internal policy evaluation | 79,090 held-out observations. Age-group thresholds were 0.035, 0.175 and 0.227. The matched threshold was 0.175. |
| Survey covariance | Historical-year linearization succeeded. Some later years contained singleton design strata. Missing intervals carry explicit reasons. |
| Figure release | Seventeen figure numbers have plots, source data, manifests and LaTeX snippets. Figure 15 requires external evaluation. |
| Verification commands | See `docs/VERIFICATION.txt` for the actual lint, unit and smoke checks for this release. |
| External protocol | Reconstructed IEEE manuscript and original script pending. Neither a final external model comparison nor an external superiority claim is available. |

The additional `ddtl` package coordinates experiments and reporting. The `docs` directory stores protocol and audit evidence. The CI workflow runs smoke-scale verification. Run-specific outputs prevent later calculations from overwriting earlier trials.
