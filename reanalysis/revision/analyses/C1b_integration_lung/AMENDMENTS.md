# Workstream C1b — amendments and additions after PROTOCOL.md was hashed

PROTOCOL.md (sha256 945125dc25a7adaf21aa9ad37b9f6afb88fd299339a0c8e9676ef439b29b3d30, recorded
2026-11-29T08:13:01Z) was not edited. No representation, key, metric, aggregate, seed, resample definition or verdict
rule was changed after hashing, and no setting was changed after results were seen. All 20 resamples were run (the
runtime contingency of section 7 was not triggered: wall time 4 h 00 min). The entries below are additions that do
not alter any reported value.

- 2026-11-29T08:15Z — Helper fix. `scripts/poll.sh` (read-only status line) matched the driver by an absolute path
  although the launcher starts it by a relative one; pattern corrected. Not part of the analysis.
- 2026-11-29T12:18Z — Addition (verification, after the results existed). `scripts/14_recheck.py` ->
  `results/validation/RECHECK_lung.json`: primary aggregates rebuilt from the unit files without the assembly code,
  silhouette_label recomputed with scikit-learn for two representations, raw principal-component-regression R2
  recomputed with numpy for the expression PCA, unit inventory. It changes no table.
- 2026-11-29 — Addition (reporting). `README.md` outcome section written; `DEVIATIONS.json` extended with operational
  notes OP1 to OP3; `scripts/09_receipt.py` re-executed so that `RECEIPT.json` lists the recheck file and the final
  deviations (the receipt written by the unattended run is kept as `RECEIPT_unattended_run.json`; the hashes of all
  tables are identical in both).
