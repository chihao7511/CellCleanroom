# Workstream F — amendments and implementation notes to PROTOCOL.md (F-v1)

PROTOCOL.md was frozen at 2026-11-29T08:36:50Z (SHA-256 d4413b41f31cff122d66d60e51e85186aa6901e72147f42cf89fe145363d9427)
and has not been edited. No coverage definition, denominator hierarchy, class threshold or reason code was changed
after results were seen. All notes are dated 2026-11-29 (UTC).

## Before the freeze (procedure)

- D1. Environment. `python3.10 -m venv` failed on the server (no ensurepip; `logs/00_env_setup_attempt1_failed.log`).
  The environment `env/` was created with the Python of `revision/envs/B` (read, not modified) and filled from PyPI
  (tiledbsoma, pyarrow, pandas and dependencies; `logs/00_env_setup.log`). These package downloads are network traffic
  in addition to the CELLxGENE metadata requests; they carry no project or personal information.
- D2. Scripts 01 (Discover API) and 02 (Census metadata) were first chained and then run in parallel to save time;
  the wrapper shell was stopped, script 01 itself kept running to completion (783/783 version histories, no failure).
- D3. Documentation files were copied from the local archive of earlier audits into `data/docs/` (hashes equal to those
  in PROTOCOL.md section 2.1). No documentation was fetched from the internet in this workstream.

## After the first run (first-run outputs kept unchanged in `results_run1_before_amendments/`)

- A1. Selected lung donors. `hlca_selected_donors.tsv` was empty of counts in run 1 because workstream D's donor
  strings come from the HLCA core object ("…sikkemalisa_001_…") while the full object uses "…sikkemalisa_002_…" with
  the same suffix. The mapping now replaces that token and asserts that all 27 donors are found in the full object and
  belong to Banovich_Kropski_2020. No other table depends on this mapping.
- A2. One HLCA donor string (…296C) is carried by two studies (Kaminski_2020 and Teichmann_Meyer_2019). Run 1 assigned
  its release rows to the first study; it is now a separate row ("<donor shared by …>"), as section 9 requires such
  donors to be reported. Banovich_Kropski_2020 is not affected.
- A3. `study_coverage.tsv`: the list in column `fallback_denominator_datasets` was written in arbitrary set order;
  it is now sorted. All other cells of the table are identical between run 1 and the final run (checked).
- A4. Recheck script 05: the count "n > N_E2" also counted the 29 corpus datasets that are not in the Census release
  (where N_E2 is undefined). It now applies the same restriction as the main table. This was an error of the recheck,
  not of the main table; after the fix all 38 comparisons agree.
- A5. Output files beyond the list in section 12, all produced by script 04 as written before the freeze and
  containing only summaries of protocol quantities: `dataset_presence_summary.tsv`, `dataset_largest_gap_component.tsv`,
  `flag_counts.tsv`, `donor_count_fingerprint_summary.tsv`, `sccello_release_eligible_but_absent_datasets.tsv`.

## Post hoc explanatory tables (script 06; file names start with `posthoc_`; NOT pre-specified)

- P1. `posthoc_banovich_donors_across_release.tsv`: prompted by the finding that all Banovich_Kropski_2020 rows of the
  HLCA full object were flagged non-primary in the release. Searches every human row of Census 2023-07-25 for the 58
  donor tokens of that study (text after "483747" in the HLCA donor string) and reports rows by primary flag.
- P2. `posthoc_listed_ids_not_in_census_release.tsv`: current tissue type, assay and collection of the listed
  identifiers that are absent from the hosted Census 2023-07-25 release.
- P3. `posthoc_cancer_rule_exceedances.tsv`: datasets where the corpus holds more cells than pass the cancer keyword
  rule (`N_E3`), showing that the rule does not reproduce the authors' exclusion.
- P4. `posthoc_study_largest_gap_component.tsv`: for each study, which step removes most rows.
- P5. `posthoc_primary_flag_changes.tsv`: size and sign of primary-flag changes between the release and today.

## Observations that qualify the frozen design (no rule changed)

- O1. The Census `obs` table omits some rows that are in the deposited H5AD file (for example organoid and cell-culture
  rows), and 29 scCello and 4 UCE identifiers are not in the hosted Census 2023-07-25 release at all. For those
  identifiers the pre-specified fallback denominator (Discover version in effect at the cutoff) is used and flagged.
  For five further datasets the corpus count exceeds the Census-based denominator; they are reported as OVER_100 /
  EXCEEDS_* and not dropped. Tier fractions (`f_prim`, `f_E2`, `f_E3`, donor fractions against the release) are
  undefined for identifiers outside the release and their distributions are over the remaining identifiers (n stated).
- O2. The assumption-based cancer tier `N_E3` failed its own check (P3) and should not be used; it was never a headline
  quantity.
- O3. The reconstruction check "dataset-donor pairs with N_E2 > 0 = 5,150 versus 5,153 in the paper" must not be read
  as an exact reproduction: the 29 corpus datasets outside the release carry further donors.
