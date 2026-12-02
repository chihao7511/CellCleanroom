"""UCE input retention per cell: replay of the production gene sampling WITHOUT any model or forward pass.

Usage (venv-uce-repair-v2 interpreter): cov_uce.py <cohort>
Uses the stored pre-processing files of the verified UCE 4-layer production invocation (protein-supported count
matrix, protein-embedding indices, chromosomes, start positions) and the package's own dataset/collator classes
(`uce.eval_data`). UCE samples 1,024 gene tokens per cell with replacement, with probability proportional to
log1p(count). Random state: seed 0 as in production, then one continuous stream (see the comment in the loop). Each rebuilt batch is hashed with the
production function and compared with the stored per-batch records of BOTH the 4-layer and the 33-layer job.
A gene counts as retained when it occurs at least once in the cell's sampled sentence.
"""
import os
import sys
for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True
import importlib.util
import pickle
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import e2common as c
from cov_masks import invocation

NAME = "input_counts_gene_symbols"
BATCH = 8


def main(cohort):
    import torch
    torch.set_num_threads(1)
    import uce.eval_data as ed
    cfg = c.COHORTS[cohort]
    out = c.RESULTS / "coverage"
    path = c.REV / "revision/D_lung_encoders/scripts/batch_store.py"
    c.need(c.sha(path) == "a5bdf4681972d6b7d9fdb761b5284a5caa1cd093013dfe565a5ee34115f6ea08", "Pinned batch_store changed")
    spec = importlib.util.spec_from_file_location("frozen_batch_store", path)
    bs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bs)
    jobs = {m: c.REV / cfg["encoder_jobs"].format(model=m) for m in ("uce_4l", "uce_33l")}
    inv = invocation(cohort, "uce_4l")
    work = inv / "work"
    done = c.read(inv / "COMPLETE.json")
    for rel in (f"work/{NAME}_counts.npz", f"work/{NAME}_pe_idx.torch", f"work/{NAME}_chroms.pkl", f"work/{NAME}_starts.pkl",
                f"work/{NAME}_shapes_dict.pkl", "work/mapping_receipt.json"):
        c.need(c.sha(inv / rel) == done["output_sha256"][rel], "Stored pre-processing file changed: " + rel)
    mapping = c.read(work / "mapping_receipt.json")
    args = SimpleNamespace(**mapping["parameters"])
    c.need(args.sample_size == 1024 and args.pad_length == 1536 and args.batch_size == BATCH, "Unexpected UCE parameters")
    with (work / f"{NAME}_shapes_dict.pkl").open("rb") as f:
        shapes = pickle.load(f)
    dataset = ed.MultiDatasetSentences(sorted_dataset_names=[NAME], shapes_dict=shapes, args=args, npzs_dir=str(work) + "/",
                                       dataset_to_protein_embeddings_path=str(work / f"{NAME}_pe_idx.torch"),
                                       datasets_to_chroms_path=str(work / f"{NAME}_chroms.pkl"),
                                       datasets_to_starts_path=str(work / f"{NAME}_starts.pkl"))
    collator = ed.MultiDatasetSentenceCollator(args)
    ids = (inv / "embedding_cell_ids.txt").read_text().splitlines()
    n, genes = shapes[NAME]
    c.need(n == len(ids) == cfg["cells"] and genes == mapping["protein_supported_genes"], "Stored UCE matrix shape differs")
    counts = np.memmap(str(work / f"{NAME}_counts.npz"), dtype="int64", mode="r", shape=(n, genes))
    pe = np.asarray(dataset.dataset_to_protein_embeddings[NAME]).astype(np.int64)
    c.need(len(pe) == genes, "Protein-embedding index length differs")
    duplicate_pe = int(len(pe) - len(np.unique(pe)))
    # full-library totals and the mask-based vocabulary mass from the cohort count file
    a, x, _ = c.load_inputs(cohort)
    c.need(a.cell_id.tolist() == ids, "Cell order differs")
    total = np.asarray(x.astype(np.float64).sum(axis=1)).ravel()
    masks = np.load(out / f"masks_{cohort}.npz")
    retained_cols = pd.Index(masks["var_names"]).get_indexer(mapping["retained_source_feature_ids"])
    c.need((retained_cols >= 0).all() and len(retained_cols) == genes, "Retained features not found in the cohort")
    vocab_mass, input_mass = np.zeros(n), np.zeros(n)
    n_expressed, n_unique, verified = np.zeros(n, int), np.zeros(n, int), np.zeros(n, bool)
    max_matrix_diff = 0.0
    picked = []
    original_choice = np.random.choice

    def recording_choice(*args, **kwargs):          # same random call; only the returned gene indices are also kept
        value = original_choice(*args, **kwargs)
        picked.append(np.array(value, copy=True))
        return value

    np.random.choice = recording_choice
    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    batches = hash4 = hash33 = 0
    skip = False
    for start in range(0, n, BATCH):
        index = start // BATCH
        rows = list(range(start, min(start + BATCH, n)))
        if skip:                                      # re-synchronisation after a mismatch (see below); cells stay unverified
            picked.extend([None] * len(rows))
            vocab_mass[rows] = input_mass[rows] = np.nan
            skip = False
            batches += 1
            continue
        batch = collator([dataset[i] for i in rows])
        digest = bs.input_hash(batch)
        r4 = bs.read(jobs["uce_4l"] / "batch_store/batches" / f"{index:08d}" / "record.json")
        r33 = bs.read(jobs["uce_33l"] / "batch_store/batches" / f"{index:08d}" / "record.json")
        c.need(r4["ids"] == [ids[i] for i in rows], "Stored batch identities differ")
        ok4, ok33 = digest == r4["input_sha256"], digest == r33["input_sha256"]
        hash4 += int(ok4); hash33 += int(ok33); batches += 1
        sentences = batch[3].numpy().astype(np.int64)
        for j, cell in enumerate(rows):
            row = np.asarray(counts[cell])
            tokens = sentences[j]
            draw = picked[cell]                       # the 1,024 sampled gene indices of this cell (with replacement)
            cols = np.unique(draw)
            c.need(len(draw) == args.sample_size and (row[cols] > 0).all(), "Sampled genes are not 1,024 draws of expressed genes")
            c.need(np.isin(pe[cols], tokens).all() and int(np.isin(tokens, pe).sum()) == args.sample_size,
                   "Sentence tokens differ from the recorded draw")
            vocab_mass[cell], input_mass[cell] = row.sum(), row[cols].sum()
            n_expressed[cell], n_unique[cell] = int((row > 0).sum()), len(cols)
            verified[cell] = ok4 and ok33
            if cell % 997 == 0:
                source = np.asarray(x[cell, retained_cols].todense()).ravel()
                max_matrix_diff = max(max_matrix_diff, float(np.abs(source - row).max()))
        c.need(len(picked) == rows[-1] + 1, "One sampling call per cell expected")
        # Random stream: the production loader (accelerate's DataLoaderShard) builds batch i+1 before batch i is handed to
        # the model, and the forward pass draws no random numbers, so sampling consumes ONE continuous numpy stream from
        # seed 0. Nothing is restored while hashes agree. After a mismatch, the stored post-forward state of that batch
        # (= state after batch i+1 was built) is restored and batch i+1 is skipped, to get back onto the production stream.
        if not ok4:
            bs.restore(r4["post_rng"])
            skip = True
    table = pd.DataFrame(dict(cell_id=ids, total_counts=total, vocab_count_share=vocab_mass / total, input_count_share=input_mass / total,
        accepted_detected_genes=n_expressed, input_genes=n_unique, limited=(n_expressed > n_unique).astype(int), exact=verified.astype(int)))
    table.to_csv(out / f"retention_uce_{cohort}.tsv.gz", sep="\t", index=False, compression={"method": "gzip", "mtime": 0})
    c.write_new(out / f"retention_uce_{cohort}.COMPLETE.json", dict(utc=c.now(), cohort=cohort, model="uce (4-layer and 33-layer share the input)",
        method="replay of production gene sampling from stored pre-processing files, verified against stored per-batch input hashes; no model",
        cells=int(n), invocation=str(inv), batches=batches, batches_input_hash_equal_uce_4l=hash4, batches_input_hash_equal_uce_33l=hash33,
        cells_exact=int(verified.sum()), exact=bool(verified.all()), duplicate_protein_embedding_indices=duplicate_pe,
        stored_matrix_vs_cohort_counts_max_abs_difference_on_sampled_cells=max_matrix_diff,
        model_forwards=0, fits=0, code_sha256=c.sha(__file__), output_sha256=c.sha(out / f"retention_uce_{cohort}.tsv.gz")))
    print(cohort, "uce batches", batches, "hash equal 4l", hash4, "33l", hash33)


if __name__ == "__main__":
    main(sys.argv[1])
