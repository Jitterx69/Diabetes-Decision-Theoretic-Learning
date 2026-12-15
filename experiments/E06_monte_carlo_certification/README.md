# E06 Monte Carlo certification

Each row in the replication parquet is an independent trial within its configuration. Use full-cdf for continuous coverage.

Run from the repository root.

```bash
.venv/bin/ddtl monte-carlo --profile publication
```

Recorded outputs are indexed under `outputs/runs/monte-carlo/`.
