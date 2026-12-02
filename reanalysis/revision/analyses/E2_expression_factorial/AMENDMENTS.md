# Workstream E2 — amendments and technical notes after PROTOCOL.md was hashed

PROTOCOL.md (sha256 ba5a6347fc1b5ce226bc9c4396479199d297e7e9c83bcafdd77a0b5e350779d9, recorded
2026-11-29T08:35:56Z) was not edited. Entries are in order of time. "Deviation" is used in the sense of
protocol section 10; everything else is a technical note.

- 2026-11-29T08:45Z — Technical note (code correction, Part 2(ii), no definition changed).
  `scripts/cov_scgpt.py` stopped for blood and skin on a check I had added myself: it required the environment
  digest of the pinned preflight to equal the one bound in the production job. That digest also hashes
  `platform.platform()`, and the server's kernel/glibc were upgraded between the blood/skin encoder runs
  (Linux-5.4.0-228, glibc 2.31) and now (Linux-5.15.0-203, glibc 2.35); Python, interpreter hash and package list
  are unchanged. The check now requires the asset and code digests and records the environment fields that differ.
  The acceptance rule of the protocol (hash of every rebuilt batch equal to the stored production input hash) is
  unchanged. The lung run of the unmodified script had already completed (844 of 844 batches identical) and is kept.
  No scGPT share of blood or skin had been computed before the correction.
- 2026-11-29T08:45Z — Technical note (code correction, Part 2(ii), no definition changed).
  `scripts/cov_uce.py` stopped in all three cohorts on its own consistency check: sampled genes were recovered from
  sentence tokens through the protein-embedding index, which is not one-to-one (e.g. lung: 18,051 genes, 18,047
  distinct indices). The sampled gene indices are now taken directly from the sampling call (`numpy.random.choice`
  is wrapped; the random stream is untouched) and the token route is kept only as a consistency check. Definition
  of "present in the input" unchanged (drawn at least once). No UCE share had been computed before the correction.
- 2026-11-29T08:46Z — Technical note (execution). The detached driver does not retry a failed task within one
  process. The five stopped coverage tasks are rerun by `scripts/supplement_coverage.sh`, which pauses one running
  single-core grid worker (SIGSTOP), runs the tasks serially on that core and continues the worker (SIGCONT), so
  that no more than 8 cores are in use at any time. The paused worker's fit is not altered (a paused process
  resumes where it stopped); its recorded wall time includes the pause.
- 2026-11-29T08:52Z — Technical note (code correction, Part 2(ii), no definition changed).
  The first UCE replay (lung, then skin) reproduced only the first batch of 3,375 / 4,250: the script restored the
  stored post-forward random state before every batch, as written in protocol section 8. That is right for scGPT
  (plain PyTorch loader; 844 / 1,063 / 2,000 batches identical) but not for UCE, whose production loader
  (accelerate `DataLoaderShard`) builds batch i+1 before batch i reaches the model; since the forward pass draws no
  random numbers, the sampling simply consumes one continuous numpy stream from seed 0. The script now does that and
  restores a stored state only to re-synchronise after a mismatch (none occurred). This departs from the wording
  "before each batch the stored post-forward random state ... is restored" of section 8 for UCE; the acceptance
  rule (batch hash equal to the stored production hash, for both UCE jobs) is unchanged and is what decides whether
  a cell is reported. The two unverified outputs were not used for any number and are kept as
  `results/coverage/attempt01_unverified/retention_uce_{lung,skin}.*`; both cohorts were rerun with the corrected
  script (blood ran only with the corrected script: 8,000 of 8,000 batches identical for both UCE jobs).
- 2026-11-29T10:11Z — Execution note. All 312 units and the nine coverage tasks finished; the driver's first run
  ended `COMPLETE_WITH_FAILURES` only because its in-memory list still held the five coverage tasks that had been
  rerun outside it (see above). Gates: blood, skin, lung PASS. 1,620 fits, all converged.
- 2026-11-29T10:14Z — Additions after results (no definition changed, nothing refitted):
  `scripts/summarize.py` renders the tables as Markdown (`results/summary_*.md`);
  `scripts/verify_replay.py` replays 18 fits from their stored parameters with independent dense code and
  rescores 18 design cells with an independent pandas implementation (`results/verification/REPLAY.json`: PASS,
  0 mismatches, max. difference 1e-16); `scripts/finalize.py` lists these files in the receipt.
- 2026-11-29T10:16Z — Execution note. The driver was started once more with every unit complete, to obtain a clean
  `STATUS.json`; it reran only `analyze.py` and `finalize.py`. The tables of the first analysis are kept as
  `results/tables.previous-<utc>/`; the numbers are identical (same predictions, same resamples).
- Deviations in the sense of protocol section 10: none in Part 1 and Part 2(i). Part 2(ii): the UCE random-state
  handling described above.
