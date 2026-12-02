"""Dictionary-level input coverage of the lung cohort per model (protocol section 9).

Same audit as skin_encoder_bridge_v1/audit_mapping.py: checkpoint dictionaries are read, no
encoder model is loaded, no forward pass. Adds the fraction of detected genes retained.
"""
import json
import pickle
import sys
from collections import Counter
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import torch

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c

OUT = c.owned(c.D / "results/coverage")
BASE = c.REV / "external_inference_v1/baseline_evidence"


def checked(path, baseline):
    expected = baseline["assets_sha256"][str(path.relative_to(c.PROJECT))]
    assert c.sha(path) == expected, path
    return expected


def main():
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=False)
    receipt = c.read(c.D / "data/lung/lung_receipt.json")
    assert c.sha(receipt["input_h5ad"]) == receipt["input_sha256"]
    bases = {name: c.read(BASE / (name + ".json")) for name in ("geneformer_v1", "scgpt_cp", "uce")}
    assets = {}
    vocab_path = c.PROJECT / "outputs/scgpt_checkpoints/scGPT_CP/vocab.json"
    assets[str(vocab_path)] = checked(vocab_path, bases["scgpt_cp"])
    vocab = json.loads(vocab_path.read_text())
    uce = c.PROJECT / "work/uce_repair_v2_20261005/model_files"
    proteins = uce / "protein_embeddings/Homo_sapiens.GRCh38.gene_symbol_to_embedding_ESM2.pt"
    chrom_path = uce / "species_chrom.csv"
    for path in (proteins, chrom_path):
        assets[str(path)] = checked(path, bases["uce"])
    loaded = torch.load(proteins, map_location="cpu", weights_only=True)
    protein_keys = {key.lower() for key in loaded}
    del loaded
    chrom = pd.read_csv(chrom_path)
    chrom_keys = set(chrom.loc[chrom.species == "human", "gene_symbol"].str.upper())
    gene_root = c.PROJECT / "external/Geneformer_code/geneformer/gene_dictionaries_30m"
    dictionaries = []
    for name in ("token_dictionary_gc30M.pkl", "ensembl_mapping_dict_gc30M.pkl"):
        path = gene_root / name
        assets[str(path)] = checked(path, bases["geneformer_v1"])
        with path.open("rb") as f:
            dictionaries.append(pickle.load(f))
    tokens, gene_mapping = dictionaries
    mapped = {key: value for key, value in gene_mapping.items() if value in tokens}
    a = ad.read_h5ad(receipt["input_h5ad"])
    ids = a.var_names.tolist()
    symbols = a.var[receipt["gene_symbol_column"]].astype(str).tolist()
    masks = {"geneformer_v1": np.array([x.upper() in mapped for x in ids]),
             "scgpt_cp": np.array([s in vocab for s in symbols]),
             "uce": np.array([s.lower() in protein_keys for s in symbols])}
    x = a.X.tocsr().astype(np.float64)
    totals = np.asarray(x.sum(axis=1)).ravel()
    detected = np.diff(x.indptr)
    assert (totals > 0).all() and (x.data > 0).all()
    binary = x.copy()
    binary.data[:] = 1.0
    per_cell = pd.DataFrame(index=a.obs_names)
    rows = []
    for model, mask in masks.items():
        mass = np.asarray(x[:, mask].sum(axis=1)).ravel() / totals
        genes = np.asarray(binary[:, mask].sum(axis=1)).ravel() / detected
        per_cell[model + "_count_mass_fraction"] = mass
        per_cell[model + "_detected_gene_fraction"] = genes
        supported = [s for s, m in zip(symbols, mask) if m]
        rows.append(dict(model=model, applies_to="uce_4l and uce_33l" if model == "uce" else model,
            dictionary="Ensembl ID -> 30M token dictionary" if model == "geneformer_v1" else
                       ("gene symbol in checkpoint vocabulary" if model == "scgpt_cp" else "gene symbol in ESM2 protein-embedding dictionary"),
            source_features=len(ids), supported_features=int(mask.sum()), cells=int(a.n_obs),
            count_mass_fraction_mean=float(mass.mean()), count_mass_fraction_median=float(np.median(mass)),
            count_mass_fraction_min=float(mass.min()), count_mass_fraction_max=float(mass.max()),
            detected_gene_fraction_mean=float(genes.mean()), detected_gene_fraction_median=float(np.median(genes)),
            detected_gene_fraction_min=float(genes.min()), zero_support_cells=int((mass == 0).sum()),
            duplicated_supported_symbols=len({s for s, n in Counter(supported).items() if n > 1}) if model != "geneformer_v1" else 0))
    missing_chrom = [ids[i] for i, s in enumerate(symbols) if masks["uce"][i] and s.upper() not in chrom_keys]
    pd.DataFrame(rows).to_csv(OUT / "input_coverage_summary.tsv", sep="\t", index=False)
    per_cell.to_csv(OUT / "input_coverage_per_cell.tsv.gz", sep="\t", index_label="cell_id")
    feature = a.var[[receipt["gene_symbol_column"]]].copy()
    for model, mask in masks.items():
        feature[model + "_supported"] = mask
    feature.to_csv(OUT / "feature_support.tsv.gz", sep="\t", index_label="source_feature_id")
    c.write_new(OUT / "COMPLETE.json", dict(utc=c.now(), status="DICTIONARY_COVERAGE_ONLY", input_sha256=receipt["input_sha256"],
        assets_sha256=assets, uce_supported_missing_chromosome=missing_chrom, summary=rows,
        boundary="Dictionary support and count mass only; sequence truncation/sampling (2,048 ranked genes for Geneformer, "
                 "512 sampled genes for scGPT, 1,024 sampled genes for UCE) is not part of these fractions.",
        outputs={p.name: c.sha(p) for p in sorted(OUT.iterdir())}, code_sha256=c.sha(__file__), model_forwards=0, fits=0))
    print(pd.DataFrame(rows).T.to_string())


if __name__ == "__main__":
    main()
