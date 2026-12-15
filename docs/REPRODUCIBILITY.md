# Reproducibility

## Environment and fast verification

Use Python 3.12 on 64-bit Linux. The tested CPU-only environment used Python 3.12.14, a two-CPU cgroup quota and an 8 GiB cgroup memory limit. Source packages live under `src/`. Run commands from the repository root. The lockfile came from the resolved environment. No public remote is configured.

```bash
make setup
make audit lint test smoke analytical
.venv/bin/ddtl diagnostics
```

Each invocation writes under `outputs/runs/<command>/<config-digest-prefix>-<run-id>/`. The unique run ID permits repeats. The metadata records configuration, source fingerprint, software versions, data receipts, seed configuration and partition hashes. Early runs were made before the first commit and have a null commit field. Their source-tree fingerprint is recorded. Failed run metadata is preserved.

## Data and classification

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

## Simulation and computational budgets

```bash
make monte-carlo PROFILE=publication
.venv/bin/ddtl full-cdf --profile publication
make benchmark PROFILE=publication
.venv/bin/ddtl stress
make figures manuscript-tables
```

The publication grid specifies eight scenarios, seven conditional sample sizes, three alpha values and 1,000 replications. The full-CDF cross-check uses the principal continuous distribution. Benchmark calls record timeouts, enumeration caps, process-lifetime peak RSS and trial status. Use `.venv/bin/ddtl benchmark --profile publication --budget 3600` for a longer run. Compare completed trials at matched dimensions and resource limits.

`make publication` executes the implemented publication-profile developmental workflow. A clean raw-data rebuild and empirical fitting require substantially more resources than the smoke run. Internal evaluation applies to the specified split of 2015 and 2019. After author confirmation of the external protocol, `.venv/bin/ddtl freeze --source <optimize-run-dir>` records the model, decision rule, sources, configuration, partitions and 2023 release fingerprint. Then `.venv/bin/ddtl external` consumes the single-use receipt. The decision to open that endpoint must precede inspecting its performance. A failed attempt is part of the research record.

## Reading the archive

The results report and manifest are under `outputs/reports/`. Read figure JSON files for caption, experiment, source-data hash and classification. Figure-specific CSV, LaTeX insertion snippet and vector/raster exports share a filename stem. Ordinary tables export CSV, Markdown and LaTeX. Large structured score files use Parquet. Runtime figures depend on hardware and load.

The downloadable ZIP includes the source, fitted estimators, development partition manifest, computed results and the current figure set. Raw survey archives and processed/harmonized raw-survey row tables are reacquired with `make data`. The archive retains metadata for superseded figure/report builds. Their earlier exports remain in the working repository. Check the portable release with `.venv/bin/python -m ddtl.verify` after setup.
