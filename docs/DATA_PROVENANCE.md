# Data provenance

## Input releases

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

## Variable lineage

`configs/cohort_harmonization.yaml` contains year-specific aliases, permissible codes and transforms. `data/manifests/codebook_evidence.csv` gives a source URL, release-document checksum and relevant codebook text for each of 39 year–field pairs. Age categories 1–4, 5–8 and 9–13 correspond to 18–39, 40–59 and 60+. BMI has two implied decimal places. The general-health and exercise variables preserve their survey question semantics. The sex field is available for auditing. Its ascertainment changed across releases. Heart disease and stroke are self-reported outcomes. The design variables are retained separately from predictive features.

`year` plus `source_row` identifies an input row within this study. Identical covariate vectors do not identify a person. Feature-pattern groups use SHA-256 of canonical float64 predictor tuples, excluding the response. Historical duplicate removal uses all original columns including the recorded response. The raw exact-row sensitivity option operates on the designated analytical feature and response projection within year.

The cohort-flow, missingness, prevalence, subgroup counts and multiplicity tables are under `outputs/runs/data-integrity/`. The raw record files, processed survey parquet, and exact partition manifest remain in the working repository. Rebuild them in another environment with `make data`.
