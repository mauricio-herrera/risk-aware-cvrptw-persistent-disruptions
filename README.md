# Risk-Aware Last-Mile Routing under Persistent Disruptions

## R3 reproducibility snapshot — v1.1.0

[Archive series (concept DOI)](https://doi.org/10.5281/zenodo.22726345) · [Original frozen evidence v1.0.0](https://doi.org/10.5281/zenodo.22726346)

- [Revised manuscript and supplementary material](revision_r3/README.md) — R3 submission snapshot, not a claim of acceptance.
- [New descriptive audit](revision_r3/scripts/audit_r5h.py) — uses the original attempt-level records, not a replay of alternative policies.
- `frozen_outputs/`, `figure_data/`, `figures/`, `audits/`, `environment/`, `scripts/`, `data_external/`: preserved historical outputs, metadata and figure/audit tooling.
- `manuscript/` and `supplement/`: historical v1.0.0 sources retained for the original audit scripts; **use `revision_r3/` for the current R3 text**.

This release supports inspection of frozen results and regeneration of publication figures. Recovered execution sources, original freeze manifests, and the bounded historical replay report are included under `revision_r3/`. All 180 archived checkpoint identities and accounting were audited, and a single historical Athens case passed all 33 replay checks. Full experimental regeneration is not claimed. No raw third-party Athens dataset is redistributed.

Verify the full archive with `shasum -a 256 -c SHA256SUMS.txt`. Run the new diagnostic from the repository root: `python3 revision_r3/scripts/audit_r5h.py frozen_outputs/R5H_CONFIRMATORY_ANALYSIS/R5H_EXANTE_EXPOST_ATTEMPTS.csv`.
