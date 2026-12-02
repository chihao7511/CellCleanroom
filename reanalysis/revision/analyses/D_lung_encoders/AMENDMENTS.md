# Workstream D — amendments and additions after PROTOCOL.md was hashed

PROTOCOL.md (sha256 3a27522147a9e2d30e9d7bafd052bb674c9f5f2cadec562d11aeba2014549f58,
recorded 2026-11-25T23:34:08Z) was not edited. No analysis rule, cohort rule, label, fold,
probe setting, seed or endpoint was changed after hashing. The entries below are additions
that do not alter any reported score.

- 2026-11-25T23:50Z — Addition (metadata only). Identifier-level check that all 27,000 selected
  cell IDs occur in the HLCA full object (dataset 9f222629…, the ID listed in the UCE and scCello
  inventories): `results/provenance/MEMBERSHIP_IN_FULL_OBJECT.json`. Made after the expression
  fits had started and before any encoder embedding of lung cells was complete; it uses no
  expression value, embedding or prediction.
- 2026-11-25T23:49Z — Execution note. Expression fits ran while the first lung encoder was
  running (allowed by protocol section 11; <= 8 probe threads). No result was inspected before
  all 96 fits and the scoring had finished (2026-11-26T18:46Z).
- 2026-11-26T03:44Z to 2026-11-29T07:39Z — Execution note. The operator's SSH route to the server
  was down. The detached drivers were unaffected: UCE-33L finished and was verified at
  2026-11-26T18:44Z, scoring at 18:46Z and the first receipt at 18:47Z, all without interaction.
- 2026-11-29T07:43Z — Addition (technical). Kill-and-resume test of the encoder wrapper on the
  64-cell skin gate input (UCE-4L; SIGKILL after 3 committed batches; resumed output byte-identical
  to the uninterrupted gate job and to the stored skin rows): `scripts/10_resume_test.sh`,
  `results/equivalence_gate/RESUME_TEST.json`, `runs/resumetest_uce_4l/`. Run after all lung
  results existed and with no other encoder active; it touches no lung data.
- 2026-11-29 — Addition (reporting). `scripts/09_finalize.py` extended to list
  `RESUME_TEST.json` and `AMENDMENTS.md`; a new dated `RECEIPT_<utc>.json` was written, the
  first receipt (`RECEIPT_20261126T184700.json`) is kept.
- Tables beyond the protocol minimum (`per_donor_scores.tsv`, `per_label_pooled_recall.tsv`,
  `fit_inventory.tsv`) are descriptive exports of the same predictions.
