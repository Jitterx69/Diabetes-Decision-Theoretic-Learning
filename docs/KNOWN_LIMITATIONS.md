# Known limitations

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
