# Revised manuscript R3 — v1.1.0 snapshot

The original frozen evidence is v1.0.0 (https://doi.org/10.5281/zenodo.22726346); the series concept DOI is https://doi.org/10.5281/zenodo.22726345. This snapshot contains the revised manuscript and supplement, descriptive diagnostic, recovered execution sources and historical validation. The revision is not an accepted manuscript. No confirmatory outputs or figures have changed.

- `execution/`: original recovered source files, seed schedules, protocol, freeze manifests and derived runtime inputs. Development/calibration inputs needed by the frozen protocol are explicitly provenance only. The full historical campaigns were not rerun.
- `audits/ENGINE_VALIDATION_REPORT.json`: the author-run bounded Athens regression (13 general gates, 33 case checks).
- `scripts/replay_historical_case.py`: run the same bounded regression against the immutable checkpoint using separately downloaded Athens data.
- `manuscript/`, `supplement/`: current sources and compiled PDFs.

From repository root, use `python revision_r3/scripts/replay_historical_case.py --data-root /path/to/data` with the environment recorded in `environment/requirements-analysis.txt`. The data directory must contain `orders/orders_simul.xlsx` and `time_and_distance_matrices/day_2/` with the four workbook matrices. Data source: https://doi.org/10.5281/zenodo.15310106. The historical runner expects its original directory layout; do not run it directly against the frozen output tree. Use a separate workspace for new experiments. See `execution/README.md` for scope and layout.

Compile manuscript and supplement with `latexmk -pdf` from their directories. Verify with `shasum -a 256 -c SHA256SUMS.txt` in this directory.
