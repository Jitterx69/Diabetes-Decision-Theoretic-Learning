# Research results

Cross-sectional classification and comorbidity associations. Figures and tables refer to the recorded survey responses.

## Analytical verification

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

Source: `outputs/runs/analytical/0ce71e1b4331-c2ad1a47/solver_results.csv`

## Historical cohort replication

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

Source: `outputs/runs/historical/fe25f3904285-bf24305f/cohort.csv`

## Historical extended benchmark

| model   |   threshold |     n |   roc_auc |   average_precision |       f1 |
|:--------|------------:|------:|----------:|--------------------:|---------:|
| lr      |        0.21 | 45895 |  0.80697  |            0.408045 | 0.456828 |
| tree    |        0.19 | 45895 |  0.795999 |            0.397924 | 0.456041 |
| xgb     |        0.25 | 45895 |  0.816686 |            0.437327 | 0.471961 |
| lgb     |        0.21 | 45895 |  0.815161 |            0.43389  | 0.470104 |
| rf      |        0.25 | 45895 |  0.812201 |            0.432378 | 0.467612 |
| mlp     |        0.24 | 45895 |  0.812832 |            0.428167 | 0.468808 |
| stack   |        0.18 | 45895 |  0.816235 |            0.437814 | 0.47371  |

Source: `outputs/runs/historical/fe25f3904285-bf24305f/historical_metrics.csv`

## Survey cohort flow

|   year |    raw |   shared_geography |   retained |   positive |   states |
|-------:|-------:|-------------------:|-----------:|-----------:|---------:|
|   2015 | 441456 |             408371 |     402780 |      58880 |       48 |
|   2019 | 418268 |             395230 |     388109 |      61433 |       48 |
|   2023 | 433323 |             415778 |     407605 |      66189 |       48 |

Source: `outputs/runs/data-integrity/c252aae12a43-3f738a5a/cohort_flow.csv`

## Calibration selection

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

Source: `outputs/runs/train/b3a030d81ee0-8f51fe81/calibration_selection.csv`

## Held-out internal contrasts

|     D_Se |   D_Se_lower |   D_Se_upper |       D_Sp |   D_Sp_lower |   D_Sp_upper | meets_endpoint   |
|---------:|-------------:|-------------:|-----------:|-------------:|-------------:|:-----------------|
| 0.478337 |     0.404151 |     0.543888 | 0.00225171 |   -0.0021369 |   0.00664002 | True             |

Source: `outputs/runs/internal/cc9e3c3ad15b-69562642/primary_contrasts.csv`

## Locked external contrasts

Unavailable. See the experiment registry.

## Constraint ablations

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

Source: `outputs/runs/ablation/6cd025abc666-d0850e64/ablations.csv`

## Historical explanation agreement

|   spearman |   kendall |   jaccard |
|-----------:|----------:|----------:|
|   0.949351 |  0.819048 |         1 |

Source: `outputs/runs/explain/07f08f000309-0355cf9b/stability.csv`

## Comorbidity associations

| outcome              | estimate   |   odds_ratio |   lower |   upper |   pearson_p |
|:---------------------|:-----------|-------------:|--------:|--------:|------------:|
| HeartDiseaseorAttack | crude      |      3.24672 | 3.15109 | 3.34525 |           0 |
| HeartDiseaseorAttack | adjusted   |      1.78197 | 1.72403 | 1.84186 |           0 |
| Stroke               | crude      |      2.74188 | 2.62602 | 2.86286 |           0 |
| Stroke               | adjusted   |      1.68633 | 1.60966 | 1.76664 |           0 |

Source: `outputs/runs/comorbidity/29b874963abf-03007634/marginal_associations.csv`

## Joint standardized prevalence

|   status |      p00 |       p10 |       p01 |       p11 |     heart |    stroke |
|---------:|---------:|----------:|----------:|----------:|----------:|----------:|
|        0 | 0.882893 | 0.0776445 | 0.0257373 | 0.0137249 | 0.0913693 | 0.0394621 |
|        1 | 0.819958 | 0.116619  | 0.0364856 | 0.0269372 | 0.143556  | 0.0634228 |

Source: `outputs/runs/comorbidity/29b874963abf-03007634/standardized.csv`

## Development policy

Model-based feasibility status: certified feasibility. Thresholds: [0.035, 0.17500000000000002, 0.227]. Matched global threshold: 0.17500000000000002. Lower and upper objective bounds: 0.32219379482189625 and 0.34865247828082224.

Source: `outputs/runs/optimize/c44165c17c75-bb00b985/policy.json`

## Interpretation

Historical Diabetes_binary codes all 4,631 publisher-designated prediabetes records as negative. The raw survey analysis explicitly includes response codes 1 and 4 in its positive class. Estimate comparisons use the stated outcome for each cohort.

AP denotes average precision. The historical manuscript does not specify its PR integration convention. DKW brackets describe a conditional independent-sampling working model. Paired held-out intervals describe the unweighted sample model. The comorbidity estimates are observational.

## Machine-readable artifacts

Every run directory contains its configuration and environment. The result manifest lists completed and failed attempts. See the registry and mathematical audit for outstanding protocol decisions.

## monte-carlo

Publication-profile measurements and event denominators are in `outputs/runs/monte-carlo/e1c58a9ee19d-14d21dbd/simulation_summary.csv`.

## benchmark

Publication-profile measurements and event denominators are in `outputs/runs/benchmark/1bfcae3506bc-8d00c79b/benchmark_summary.csv`.
