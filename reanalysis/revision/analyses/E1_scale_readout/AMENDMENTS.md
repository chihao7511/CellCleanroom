# Workstream E1 — amendments, additions and execution notes after PROTOCOL.md was hashed

PROTOCOL.md (sha256 3e68e362e428b883a0ae4864e9faac2afd94a906a2b602e160e8d70782f7e49c, recorded
2026-11-29T08:23:51Z) was not edited.

## Deviations (protocol section 10)

None. No cohort, cell, label, fold, test set, representation recipe, training-size grid, order definition,
classifier or readout setting, seed, endpoint, bootstrap, gate criterion, summary rule or reading rule was changed.
All 10 orders of both axes were run; the runtime contingency of section 9 was not triggered (grid wall time
3 h 14 min). No unit was refitted, moved or deleted. No analysis script that produces a result
(`e1_common.py`, `e1_task.py`, `e1_gate.py`, `e1_scoring.py`, `e1_score.py`, `e1_driver.py`) was changed after the
hash; their hashes equal `code_sha256_at_freeze` in `PROTOCOL.sha256.json`.

## Additions (none changes a result)

- 2026-11-29T08:24Z — `scripts/launch.sh` (starts or resumes the driver).
- 2026-11-29T08:31Z — `scripts/e1_readme_tables.py`: prints the result tables as markdown (rounding and layout
  only). Written while the gate fits were running, before any result existed; tried on the synthetic tables.
  Its output for the study tables is `results/SUMMARY_TABLES.md`.
- 2026-11-29T09:45Z — `scripts/e1_verify.py` and `scripts/e1_replay_check.py`, written while the grid was running
  and before any score existed; run once after the grid had finished (12:28Z).
  `e1_verify.py` is read-only (hashes, training-set digests, sizes, nesting; `results/verify/VERIFY_*.json`).
  `e1_replay_check.py` refits 12 reduced-size units (3 cohorts x expression, Geneformer x 2 units, fold 0) with
  code that rebuilds the training subset directly from the protocol text; these are 12 additional fits on study
  data that the protocol did not list. They are a verification replicate only, produce no table, and all 12
  reproduced the stored unit exactly (`results/verify/REPLAY_CHECK_*.json`).
- 2026-11-29T12:32Z — `scripts/e1_finalize.py` extended to list `results/verify/*`, `results/SUMMARY_TABLES.md`
  and `scripts/sync_local.sh` in the receipt; `scripts/sync_local.sh` added. A new dated `RECEIPT_<utc>.json` was
  written; the first receipt (`RECEIPT_20261129T122712.json`) is kept.

## Execution notes

- Timeline (UTC, 2026-11-29): protocol hash 08:23:51; driver start and first fit on study data 08:24:00; gate
  fits finished and all three gate comparisons written 09:13; grid 09:13–12:27; scoring and first receipt 12:27.
  One driver invocation; no worker failed (120 of 120 worker exit records with return code 0); nothing was resumed.
- What was looked at before all units were complete: worker log lines (unit name, training size, seconds,
  iteration count, convergence flag), `STATUS.json`, the three gate records, and at 09:20Z a count of changed
  predictions between the one-thread and the original-thread full-size fits for the six blood tasks finished by
  then (the numerical check of protocol section 8). No endpoint, contrast or curve was computed or seen before
  scoring ran once on the complete set.
- Cost: 32.0 CPU-hours of fit time (pilot estimate about 30), wall time 4 h 03 min including the gate. Per-iteration
  cost was about three times the synthetic pilot (machine load about 27 during the run).
- CPU use: workers used CPUs 160–169 only (at most 10). While gate fits or the grid were running, three short
  read-only commands of a few seconds each (table formatting on the synthetic tables twice, one marker comparison)
  were run by hand on CPU 159, i.e. briefly an eleventh CPU. The driver process itself (sleeping between polls) was not pinned.
- The protocol's gate wording "all 20 fits" is per cohort (5 representations x 4 folds); 60 fits in total.
