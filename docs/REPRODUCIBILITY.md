# Reproducibility

## Reproducibility Layers

### 1. No-download validation

The following commands validate the public package and a toy genealogy audit:

```bash
python -m pip install -e ".[test]"
cellcleanroom validate-release
python -m cellcleanroom.audit examples/demo_datasets.csv examples/demo_corpora.csv
pytest -q
```

These checks do not require biological matrices or model checkpoints.

### 2. Released analytical records

The frozen release under `release/cellcleanroom_benchmark_v0_1/` contains:

- target-corpus relationship calls;
- study-level clean split assignments;
- task registry and task cards;
- per-task deterministic split manifests;
- split-level performance summaries and uncertainty records;
- label-prior-adjusted deltas and reference contrasts;
- candidate admission and exclusion decisions;
- external-adapter demonstration records;
- machine-readable supplementary tables.

`MANIFEST.json` and `release_checksums.sha256` bind the released files to the
v0.1.0 snapshot.

### 3. Full model-level rerun

A full rerun additionally requires public source matrices and original model
artifacts. These files are not redistributed because of size and upstream
licensing boundaries. The relevant CellCleanroom wrappers are included:

- `cellcleanroom/scgpt_embed.py`
- `cellcleanroom/prepare_geneformer_h5ad.py`
- `cellcleanroom/geneformer_cpu_embed.py`
- `cellcleanroom/extract_obsm_embedding.py`
- `cellcleanroom/embedding_linear_probe.py`

The manuscript reports frozen model families and task definitions. Users
should record the exact upstream checkpoint, version, checksum and licence when
repeating a model-level analysis.

## Inference Boundary

Cells are observations, but donor and tissue are the biological grouping units
for grouped validation. Split-resampling intervals summarize the observed
random repeats and grouped folds; they are not population confidence
intervals.

## Provenance Boundary

An exact or possible target-corpus relationship is evidence about dataset
genealogy. It is not proof that a model memorized a benchmark. An unresolved
relationship is reported as unresolved rather than clean.

