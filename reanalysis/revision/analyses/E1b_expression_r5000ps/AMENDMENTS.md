# Workstream E1b — amendments, additions and execution notes after PROTOCOL.md was hashed

PROTOCOL.md (sha256 110a54a6ae901d08c6c9a856c48752eae0f247711999e09075b012c8b41c1ede, recorded
2026-11-29T12:43:21Z) was not edited.

## Deviations (protocol section 9)

None. The arm definition, the grid, the readout settings and their pairing with the stored E1 units, the gate
criterion, the endpoints, the donor draws and the reading rules were not changed. All 10 orders were run; the
runtime contingency was not triggered. No unit was refitted, moved or deleted. Every script listed in
`code_sha256_at_freeze` (`e1b_common.py`, `e1b_task.py`, `e1b_gate.py`, `e1b_score.py`, `e1b_driver.py`,
`e1b_replay_check.py`, `e1b_finalize.py`, `02_synthetic_test.py`) is unchanged. Nothing in `E1_scale_readout/` or
`E2_expression_factorial/` was written.

## Additions (none changes a result)

- `scripts/launch.sh` existed at the freeze but is a shell file and is not in `code_sha256_at_freeze`.
- 2026-11-29T12:44Z — `scripts/e1b_readme_tables.py` (prints the tables as markdown; rounding and layout only),
  written while the gate fits were running and tried on the synthetic tables. At 13:59Z, after the results had
  been seen, one layout defect was corrected (the "status by size" column used a table separator character);
  `results/SUMMARY_TABLES.md` is its output.
- 2026-11-29T13:59Z — `scripts/sync_local.sh` (copies small files to the local mirror).
- After README.md and this file were written, `e1b_finalize.py` was run again; the first receipt
  (`RECEIPT_20261129T135721.json`) is kept.

## Execution notes

- Timeline (UTC, 2026-11-29): protocol hash 12:43:21; driver start and first fit on study data 12:43:24; gate
  fits and the three gate comparisons 12:45; grid 12:45–13:54; replay check 13:54–13:57; scoring and first
  receipt 13:57. One driver invocation; 24 of 24 worker exit records with return code 0; nothing was resumed.
- Looked at before all units were complete: worker log lines (unit, training size, seconds, iterations,
  convergence), `STATUS.json` and the three gate records. No endpoint of the new arm at a reduced size or under
  kNN/MLP was computed or seen before scoring ran once on the complete set.
- Cost: 9.4 CPU-hours (feature construction and fits; the protocol estimated 10–25), wall time 1 h 14 min.
- CPU use: workers on CPUs 160–169 only. At 12:44Z two short runs of the table formatter on the synthetic tables
  (a few seconds, read-only) were started without CPU pinning while ten gate workers were running.
- Naming: for contrast (c), new arm minus published expression, the trend classes are written
  `toward_new_arm` / `toward_published` and the status `above_published` / `below_published`; the rule is the
  one of the protocol.
