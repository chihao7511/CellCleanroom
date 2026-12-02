# Workstream E3 — amendments after PROTOCOL.md was hashed

PROTOCOL.md (sha256 448ff308abe360c73b64a511167b950e7cd4d2282ea352c7d711e1757c83953b, recorded
2026-11-30T03:15:50Z) was not edited. Entries in order of time. "Deviation" as defined in protocol section 8.

- 2026-11-30T03:16–03:34Z — **Deviation 1 (mask gate evaluated a second time; reported to the coordinator).**
  What happened: the first evaluation of the mask share gate (protocol section 3, criterion (c): recomputed count
  share equal to E2's stored `input_count_share` for every cell, exact floating-point equality) returned FAIL for
  all nine masks: between 54 % and 97 % of the cells identical (e.g. blood Geneformer 41,531 of 64,000, lung scGPT
  16,727 of 27,000, skin UCE 32,066 of 34,000), largest difference 1.1e-16 (one unit in the last place) in every case, while criteria (a) and (b) were met for every cell (replay
  exact for all cells, all batch hashes and random states equal to the stored production records, mask a subset
  of the non-zero counts, stored number of genes reproduced for every cell).
  Cause: a defect in my gate code, not in a mask. `e3_masklib.finish` read E2's stored share table with pandas'
  default float parser, which does not guarantee the nearest double of the stored decimal text; the stored text
  itself is exact.
  What was done: `scripts/e3_mask_recheck.py` evaluates criterion (c) a second time on the unchanged mask files
  (SHA-256 required to equal the one in the first receipt), reading the stored table with the correctly rounding
  parser (`float_precision="round_trip"`) and recording, for comparison, the result with the default parser. The
  criterion itself (exact equality for every cell) is unchanged. The first receipts
  (`results/masks/mask_*.COMPLETE.json`, status FAIL) are kept; the second evaluation is written to
  `mask_*.RECHECK.json`. `e3common.mask_gate` (new) takes the second evaluation where the first failed;
  `e3_task.py`, `e3_driver.py`, `e3_analyze.py`, `e3_finalize.py` were changed to use it and nothing else.
  Why this is a deviation: the protocol says that a mask that fails its gate is not used. The masks are used on the
  strength of the second evaluation. No masked fit, prediction or score existed when this was decided (the driver
  had blocked all masked units); the all-ones gate fits were running or finished and are unaffected.
  Outcome of the second evaluation (03:23–03:34Z, `logs/mask_recheck_<cohort>.log`): all nine masks PASS — every
  cell identical (64,000 / 34,000 / 27,000 of 64,000 / 34,000 / 27,000 for each of the three models); with the
  default parser the same comparison reproduces the first counts exactly, and the two parsers differ from each
  other by one unit in the last place in the affected cells.
- 2026-11-30T03:31Z — Execution note. First driver run ended `COMPLETE_WITH_FAILURES` by design: the nine mask tasks
  and the 36 all-ones units were complete, the fitting gates of blood, skin and lung were PASS (0 of 192,000 /
  68,000 / 54,000 predictions differing in each of the three comparisons, coefficients bitwise identical), and the
  144 masked units were blocked by the failed first mask evaluation. Its tables (unmasked arms only) are kept as
  `results/tables.previous-<utc>/`. The driver was started again after the second evaluation.
