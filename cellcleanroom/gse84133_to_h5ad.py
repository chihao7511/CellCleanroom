"""Convert the GSE84133 GEO family tar into a compact human pancreas H5AD."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import tarfile
from pathlib import Path
from typing import TextIO

import numpy as np
import pandas as pd
from scipy import sparse


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tar", default="outputs/gse84133_pilot/GSE84133_RAW.tar")
    parser.add_argument("--out", default="outputs/gse84133_pilot/gse84133_human_pancreas.h5ad")
    parser.add_argument("--summary", default="outputs/gse84133_pilot/gse84133_human_pancreas_h5ad_summary.json")
    parser.add_argument("--species-prefix", default="human")
    args = parser.parse_args(argv)

    result = convert_tar_to_h5ad(
        Path(args.tar),
        Path(args.out),
        Path(args.summary),
        species_prefix=args.species_prefix,
    )
    print(f"Wrote GSE84133 H5AD {result['shape']} to {args.out}")
    return 0


def convert_tar_to_h5ad(tar_path: Path, output_h5ad: Path, summary_path: Path, species_prefix: str) -> dict[str, object]:
    import anndata as ad

    matrices: list[sparse.csr_matrix] = []
    obs_rows: list[dict[str, object]] = []
    gene_names: list[str] | None = None

    with tarfile.open(tar_path) as archive:
        for member in sorted(archive.getmembers(), key=lambda item: item.name):
            if not member.isfile() or not member.name.endswith(".csv.gz"):
                continue
            sample = _sample_from_member(member.name)
            if not sample.startswith(species_prefix):
                continue
            with _open_member_text(archive, member) as handle:
                reader = csv.reader(handle)
                header = next(reader)
                current_genes = header[3:]
                if gene_names is None:
                    gene_names = current_genes
                elif gene_names != current_genes:
                    raise ValueError(f"Gene headers differ in {member.name}")

                data: list[float] = []
                indices: list[int] = []
                indptr = [0]
                for row in reader:
                    if len(row) < 4:
                        continue
                    counts = np.asarray(row[3:], dtype=np.float32)
                    nonzero = np.flatnonzero(counts)
                    data.extend(counts[nonzero].tolist())
                    indices.extend(nonzero.astype(np.int32).tolist())
                    indptr.append(len(data))
                    obs_rows.append(
                        {
                            "cellcleanroom_cell_id": row[0],
                            "barcode": row[1],
                            "cell_type": row[2] or "unknown",
                            "donor_id": sample,
                            "sample_id": sample,
                            "tissue": sample,
                            "true_tissue": "pancreas",
                            "organism": "Homo sapiens",
                            "dataset_family": "gse84133_pancreas",
                            "geo_accession": "GSE84133",
                            "risk_group": "exact_overlap",
                            "heldout_axis_note": "single-tissue dataset; tissue column stores donor/sample groups for current split API",
                        }
                    )
                matrix = sparse.csr_matrix(
                    (
                        np.asarray(data, dtype=np.float32),
                        np.asarray(indices, dtype=np.int32),
                        np.asarray(indptr, dtype=np.int64),
                    ),
                    shape=(len(indptr) - 1, len(gene_names)),
                )
                matrices.append(matrix)

    if gene_names is None or not matrices:
        raise ValueError(f"No {species_prefix} matrices found in {tar_path}")

    x = sparse.vstack(matrices, format="csr")
    obs = pd.DataFrame(obs_rows)
    obs.index = obs["cellcleanroom_cell_id"].astype(str)
    var = pd.DataFrame(
        {
            "gene_symbols": gene_names,
            "feature_name": gene_names,
        },
        index=pd.Index(gene_names, name="gene_symbol"),
    )
    adata = ad.AnnData(X=x, obs=obs, var=var)
    adata.uns["cellcleanroom"] = {
        "source": "GSE84133 GEO family tar",
        "geo_accession": "GSE84133",
        "risk_evidence": "exact GEO overlap with curated Geneformer pancreas-overlap corpus note",
        "split_axis_note": "GSE84133 has one anatomical tissue; donor/sample heldout is stored in both donor_id and tissue for current APIs.",
    }

    output_h5ad.parent.mkdir(parents=True, exist_ok=True)
    adata.write_h5ad(output_h5ad, compression="gzip")
    result = {
        "input_tar": str(tar_path),
        "output_h5ad": str(output_h5ad),
        "shape": [int(adata.n_obs), int(adata.n_vars)],
        "donors": sorted(obs["donor_id"].unique().tolist()),
        "labels": int(obs["cell_type"].nunique()),
        "nonzero": int(x.nnz),
        "risk_evidence": adata.uns["cellcleanroom"]["risk_evidence"],
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def _sample_from_member(name: str) -> str:
    parts = name.split("_")
    return parts[1] if len(parts) > 1 else parts[0]


def _open_member_text(archive: tarfile.TarFile, member: tarfile.TarInfo) -> TextIO:
    binary = archive.extractfile(member)
    if binary is None:
        raise FileNotFoundError(member.name)
    return gzip.open(binary, mode="rt", newline="")


if __name__ == "__main__":
    raise SystemExit(main())

