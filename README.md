# CellCleanroom

CellCleanroom connects public study provenance with group-aware evaluation
and reference-sensitive comparisons in single-cell foundation-model benchmarks.
It separates source linkage, held-out prediction performance, and the
definition of a relative effect.

## Revision Analyses (2026)

The analyses added for the revised manuscript (validation of record matching against documented training inventories, three matched cohorts with four pretrained encoders, the factorial experiment of the expression baseline, input truncation, batch integration, perturbation prediction and the reference experiments) are in [`reanalysis/revision`](reanalysis/revision). Its README maps every folder to the section, figure and table of the article.

## Current Count-Input Reanalysis

The current manuscript is **Study provenance and evaluation sensitivity in
single-cell foundation model benchmarks**. Its count-input analysis supersedes
the earlier transformed-input model comparisons for the primary results.

Download both companions and extract them into the same directory:

- [Reanalysis code](reanalysis/v8/CellCleanroom_Reanalysis_Code_v8.zip)
- [Source data and retained predictions](reanalysis/v8/CellCleanroom_Source_Data_v8.zip)
- [Archive SHA-256 checksums and scope](reanalysis/v8/ARCHIVES.json)

Both archives use the root `CellCleanroom_score_reproduction_v8`. From that
directory, with Python 3.10 or newer:

```bash
python3 -B v8_code_reproduce.py --output ../reproduced_scores
python3 -B -m unittest discover -s . -p test_v8_code.py -v
```

The score-reproduction entry point uses only the Python standard library. It
recomputes 677 fold records, 87 split summaries, 28 primary effects and 60
matched-model comparisons from the supplied predictions, checking their
agreement with frozen tables. There are 534,248 prediction occurrences across
29 runs, not that many independent cells or biological samples.

This entry point does **not** rerun raw-data processing, embedding inference or
probe fitting. Source-code snapshots and historical environment records have
their separately stated scope inside the companion. They do not constitute
a portable model-inference installation. No raw expression matrices, weights
or embedding arrays are redistributed. Refer to the companion's source-data
and third-party notices for attribution and reuse boundaries.

Current manuscript figures are numbered 1-8. The repository's legacy
`figures/` directory contains the earlier 13-figure design and must not be used
as the current manuscript figure set. This update distributes reproducibility
materials, not the unapproved manuscript or its current figure artwork.

## Historical Software Release

The original [v0.1.0 release](https://github.com/chihao7511-cmd/CellCleanroom/releases/tag/v0.1.0)
and [DOI 10.5281/zenodo.21713927](https://doi.org/10.5281/zenodo.21713927)
remain available. That DOI identifies the original release, not the current
count-input companion. `CITATION.cff`, `release/cellcleanroom_benchmark_v0_1/`,
the legacy figure directory, and the original validation commands concern that
historical software release unless explicitly stated otherwise.

Historical utilities include `cellcleanroom/` for provenance auditing and split
construction, `examples/` for a toy metadata audit, and `tests/` for the public
software surface. Installation and validation are documented in
[the original reproducibility guide](docs/REPRODUCIBILITY.md). Do not substitute
legacy encoder scores for the count-input tables in the current companion.

## Interpretation

The provenance inventory contains 54 public assets and six corpus-disclosure
records, giving 324 comparisons. Shared publication identifiers describe
study-level relationships, not cell-level membership or proof of memorization.
Unresolved relationships are not evidence of independence. Prediction tasks
retain their recorded donor, nominal-group and label identities; coverage and
metric definitions must accompany their scores.

## License

Original CellCleanroom code is distributed under [Apache-2.0](LICENSE).
Third-party datasets, code and model assets retain their own terms. The
reanalysis archives include their applicable notices and provenance records.
