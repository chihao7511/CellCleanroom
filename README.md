# CellCleanroom

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Release](https://img.shields.io/badge/release-v0.1.0-2f6f6d.svg)](https://github.com/chihao7511-cmd/CellCleanroom/releases/tag/v0.1.0)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21713927.svg)](https://doi.org/10.5281/zenodo.21713927)

CellCleanroom is a genealogy-aware evaluation framework for public single-cell
foundation-model benchmarks. It separates three questions that are often
conflated:

1. Is the evaluation dataset related to a disclosed model-training corpus?
2. Does performance change when cells are held out by donor or tissue?
3. Does the interpretation change when the reference task changes?

The repository accompanies the manuscript *Genealogy-aware evaluation reveals
reference dependence in single-cell foundation-model benchmarks*.

## What Is Included

- `cellcleanroom/`: audit, split, registry, adapter and evaluation utilities.
- `release/cellcleanroom_benchmark_v0_1/`: frozen machine-readable benchmark
  records, task cards, split manifests and supplementary tables.
- `figures/`: the 13 manuscript figures from the locked v14 export.
- `examples/`: toy metadata for a no-download smoke test.
- `tests/`: self-contained tests for the public code surface.
- `docs/REPRODUCIBILITY.md`: validation and full-rerun boundaries.

Raw expression matrices, model checkpoints and embedding arrays are not
redistributed. Their original repositories and licences remain authoritative.

## Installation

```bash
git clone https://github.com/chihao7511-cmd/CellCleanroom.git
cd CellCleanroom
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[test]"
```

Python 3.10 or newer is required.

## Five-Minute Validation

Validate the frozen release:

```bash
cellcleanroom validate-release
```

Run a toy genealogy audit:

```bash
python -m cellcleanroom.audit \
  examples/demo_datasets.csv \
  examples/demo_corpora.csv
```

Run the public tests:

```bash
pytest -q
```

## Release Scope

Version `v0.1.0` contains:

- 54 public benchmark targets compared with six disclosed corpus inventories;
- all 324 target-corpus relationship records;
- eight fixed evaluation tasks containing 43,354 cells;
- random-cell, donor-heldout and tissue-heldout summaries;
- label-prior, HVG-expression, scGPT, Geneformer and UCE feature layers where
  available;
- deterministic task and split manifests;
- candidate admission and exclusion records;
- final figures and machine-readable supplementary tables.

An exact or possible genealogy relationship is reported as provenance
evidence. It is not treated as proof of memorization. Unresolved ancestry is
not labeled clean.

## Reproducibility Boundary

The compact release can be validated without downloading biological matrices
or foundation-model checkpoints. A full model-level rerun requires the public
source datasets and the original scGPT, Geneformer and UCE artifacts. See
[REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) and
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Citation

Citation metadata are provided in [`CITATION.cff`](CITATION.cff). The archived
v0.1.0 release is available at
[https://doi.org/10.5281/zenodo.21713927](https://doi.org/10.5281/zenodo.21713927).

## License

CellCleanroom code is released under the
[Apache License 2.0](LICENSE). Third-party datasets, model code and checkpoints
remain subject to their original terms and are not relicensed here.
