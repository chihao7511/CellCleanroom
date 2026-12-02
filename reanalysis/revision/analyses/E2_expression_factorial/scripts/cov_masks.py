"""Vocabulary masks per cohort and model (dictionary look-ups only; no model, no fit, no forward pass).

geneformer_v1 : Ensembl ID (version stripped, upper case) -> 30M Ensembl mapping -> present in the 30M gene-median
                and token dictionaries (the genes the V1 tokenizer can rank);
scgpt_cp      : gene symbol present in the checkpoint vocabulary (must equal the stored mapping receipt count);
uce           : source features retained by the UCE protein-embedding filter, read from the stored mapping receipts of
                the UCE 4-layer and 33-layer jobs (identical lists required);
all_four      : accepted by all of the above.
"""
import json
import pickle
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import e2common as c

OUT = c.RESULTS / "coverage"
BASE = c.REV / "external_inference_v1/baseline_evidence"


def invocation(cohort, model):
    job = c.REV / c.COHORTS[cohort]["encoder_jobs"].format(model=model)
    c.need((job / "VERIFIED.json").exists(), "Encoder job not verified: " + str(job))
    return job / "invocations" / Path(c.read(job / "COMPLETE.json")["invocation"]).name


def checked(path, baseline):
    c.need(c.sha(path) == baseline["assets_sha256"][str(path.relative_to(c.PROJECT))], "Pinned asset changed: " + str(path))
    return path


def geneformer_dictionaries():
    base = c.read(BASE / "geneformer_v1.json")
    root = c.PROJECT / "external/Geneformer_code/geneformer/gene_dictionaries_30m"
    out = []
    for name in ("token_dictionary_gc30M.pkl", "ensembl_mapping_dict_gc30M.pkl", "gene_median_dictionary_gc30M.pkl"):
        with checked(root / name, base).open("rb") as f:
            out.append(pickle.load(f))
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tokens, mapping, medians = geneformer_dictionaries()
    vocab = json.loads(checked(c.PROJECT / "outputs/scgpt_checkpoints/scGPT_CP/vocab.json", c.read(BASE / "scgpt_cp.json")).read_text())
    rows = []
    for cohort, cfg in c.COHORTS.items():
        receipt = c.read(c.REV / cfg["inference_receipt"])
        c.need(receipt["input_sha256"] == cfg["counts_sha256"], "Inference receipt bound to another count file")
        var = ad.read_h5ad(c.REV / cfg["counts"], backed="r").var
        ids = [str(v) for v in var.index]
        symbols = var[receipt["gene_symbol_column"]].astype(str).tolist()
        mapped = [mapping.get(v.split(".")[0].upper()) for v in ids]
        gf = np.array([m is not None and m in medians and m in tokens for m in mapped])
        gf_token = np.array([tokens[m] if ok else -1 for m, ok in zip(mapped, gf)], dtype=np.int64)
        sc = np.array([s in vocab for s in symbols])
        stored = c.read(invocation(cohort, "scgpt_cp") / "work/mapping_receipt.json")
        c.need(int(sc.sum()) == stored["matched_genes"] and stored["input_genes"] == len(ids), "scGPT mask differs from the stored mapping receipt")
        u4 = c.read(invocation(cohort, "uce_4l") / "work/mapping_receipt.json")
        u33 = c.read(invocation(cohort, "uce_33l") / "work/mapping_receipt.json")
        c.need(u4["retained_source_feature_ids"] == u33["retained_source_feature_ids"], "UCE 4-layer and 33-layer retained different features")
        retained = u4["retained_source_feature_ids"]
        c.need(len(set(retained)) == len(retained) and set(retained).issubset(ids), "UCE retained features are not unique source features")
        keep = set(retained)
        uce = np.array([v in keep for v in ids])
        c.need(int(uce.sum()) == u4["protein_supported_genes"], "UCE mask size differs from receipt")
        both = gf & sc & uce
        np.savez_compressed(OUT / f"masks_{cohort}.npz", geneformer_v1=gf, scgpt_cp=sc, uce=uce, all_four=both,
                            geneformer_token=gf_token, var_names=np.array(ids), uce_retained_order=np.array(retained))
        for name, m in (("geneformer_v1", gf), ("scgpt_cp", sc), ("uce", uce), ("all_four", both)):
            rows.append(dict(cohort=cohort, vocabulary=name, applies_to="uce_4l and uce_33l" if name == "uce" else name,
                             source_genes=len(ids), accepted_genes=int(m.sum()), accepted_fraction=float(m.mean())))
    pd.DataFrame(rows).to_csv(OUT / "masks_summary.tsv", sep="\t", index=False)
    c.write_new(OUT / "MASKS_COMPLETE.json", dict(utc=c.now(), rows=rows, model_forwards=0, fits=0, code_sha256=c.sha(__file__),
                outputs={p.name: c.sha(p) for p in sorted(OUT.glob("masks_*"))}))
    print(pd.DataFrame(rows).to_string())


if __name__ == "__main__":
    main()
