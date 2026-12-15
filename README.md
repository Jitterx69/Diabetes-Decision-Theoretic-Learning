# Diabetes Decision-Theoretic Learning

This repository studies contemporaneous classification of self-reported diabetes status and its association with reported heart disease and stroke. The historical study uses the publisher's processed BRFSS 2015 binary dataset. The extension uses independent analytical partitions of the 2015 and 2019 annual survey files and reserves the 2023 performance evaluation.

**Outcome correction.** The full binary CSV and the full three-category CSV have identical predictor rows in the same order. Every one of the 4,631 prediabetes records has binary label zero. The raw-survey extension explicitly includes recorded prediabetes in its positive class. Use the outcome definition for the cohort being cited.

## Read the results

- `outputs/reports/RESEARCH_RESULTS.md` contains observed results and their producing files.
- `outputs/reports/result_manifest.json` indexes runs, including failed attempts. Every run has a configuration digest, timestamp and environment.
- `docs/EXPERIMENT_REGISTRY.md` describes E01–E11 and outstanding work.
- `docs/MATHEMATICAL_AUDIT.md` documents the definitions, corrections and assumptions.
- `docs/DATA_PROVENANCE.md` records dataset identity, harmonization and inclusion criteria.
- `docs/TREE.txt` lists the delivered repository contents.

## Reproduce the mathematical check

Run in a Linux shell with Python 3.12, GNU Make and a CPU. The dependency lock records the tested Linux environment.

```bash
make setup
make lint test smoke analytical
```

The analytical run evaluates 441 threshold pairs. The population problem has 37 feasible policies and an optimum of 0.220533820209 at (0.50, 0.50). The conservative policy uses (0.45, 0.55). Source tables and PDF, SVG and 600-DPI PNG figures are written under `outputs/runs/analytical/`.

## Reproduce the survey analysis

```bash
make data
make reproduce
.venv/bin/ddtl train
.venv/bin/ddtl calibration
.venv/bin/ddtl optimize
.venv/bin/ddtl internal
```

The estimator uses an explicit developmental feature configuration. The source-specific search space in the reconstructed IEEE manuscript is awaiting reconciliation. The observed internal endpoint applies to unweighted held-out respondents in the two development years. The finite-sample certificate uses a conditional independent-sampling model.

See `docs/REPRODUCIBILITY.md` for simulations, comparative policies, comorbidity models, figures and the separate external evaluation command. Raw releases are reacquired from their publishers and checked against the saved manifests. Submitted manuscript material stays private.

## Research attribution

Ommjeet Panda is the author named in the supplied corrected historical manuscript. The extension directive lists Ommjeet Panda and Mohit Ranjan, Department of Robotics and AI. The archive supplies computational evidence and identifies which measurements remain unavailable.
