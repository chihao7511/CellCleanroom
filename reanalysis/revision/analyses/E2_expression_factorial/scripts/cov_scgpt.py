"""scGPT CP input retention per cell: replay of the production input construction WITHOUT any forward pass.

Usage (venv-scgpt-repair-v2 interpreter): cov_scgpt.py <cohort>
The pinned kernel `external_inference_v1/run_inference.py::scgpt` is executed up to the point where the production
batch loop starts (vocabulary matching, model construction and weight loading as in production, so that the random
state is the production state); the batch loop is replaced by one that only builds the batches (non-zero genes of
the vocabulary-matched matrix, value binning, random sampling of 511 genes when a cell has more) and never calls the
model. Each rebuilt batch is hashed with the production function and compared with the stored per-batch record of
the verified production job (input hash and random-state hash); after each batch the stored post-forward random
state is restored, exactly as the production resume code does. A cell's retention is reported as exact only if its
batch hash equals the stored hash.
"""
import os
import sys
for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import e2common as c
from cov_masks import invocation

D_SCRIPTS = c.REV / "revision/D_lung_encoders/scripts"
PINS = {"run_inference.py": "9ea555ab66878ba45d31ad9f21dd4f7dbef386ad84e70bc2a6bfc85017e29cf7",
        "batch_store.py": "a5bdf4681972d6b7d9fdb761b5284a5caa1cd093013dfe565a5ee34115f6ea08"}


def load(name, path, digest):
    c.need(c.sha(path) == digest, "Pinned code changed: " + str(path))
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Done(Exception):
    pass


def main(cohort):
    import torch
    cfg = c.COHORTS[cohort]
    out = c.RESULTS / "coverage"
    v1 = load("frozen_v1", c.REV / "external_inference_v1/run_inference.py", PINS["run_inference.py"])
    bs = load("frozen_batch_store", D_SCRIPTS / "batch_store.py", PINS["batch_store.py"])
    job = c.REV / cfg["encoder_jobs"].format(model="scgpt_cp")
    inv = invocation(cohort, "scgpt_cp")
    receipt_path = (c.REV / cfg["inference_receipt"]).resolve()
    started = c.read(inv / "STARTED.json")
    c.need(c.sha(receipt_path) == started["binding"]["receipt_sha256"], "Receipt differs from the production binding")
    r0 = c.read(receipt_path)
    a, r, ids = v1.validate_input(r0["input_h5ad"], receipt_path, c.sha(receipt_path), "scgpt_cp")
    pre, imported, prior = v1.preflight("scgpt_cp")
    for key in ("assets_digest", "code_digest"):
        c.need(pre[key] == started["binding"][key], "Assets/code differ from the production binding: " + key)
    # The environment digest also hashes platform.platform(); the server's kernel/glibc were upgraded between the blood/skin
    # production runs and now, so it is recorded, not required. The proof of identity is the per-batch input hash below.
    old_env = started["preflight"]["environment"]
    env_note = dict(environment_digest_equal=pre["environment_digest"] == started["binding"]["environment_digest"],
                    fields_that_differ=sorted(k for k in old_env if old_env[k] != pre["environment"].get(k)),
                    platform_production=old_env.get("platform"), platform_now=pre["environment"].get("platform"))
    n_counts = a.obs["n_counts"].to_numpy().astype(np.float64)
    result = {}

    def replay_loop(adata, cell_embedding_mode="cls", model=None, vocab=None, max_length=1200, batch_size=64,
                    model_configs=None, gene_ids=None, use_batch_labels=False):
        from torch.utils.data import DataLoader, SequentialSampler
        from scgpt.data_collator import DataCollator
        assert (cell_embedding_mode, max_length, batch_size, use_batch_labels) == ("cls", 512, 32, False)
        assert adata.obs_names.tolist() == ids
        counts = adata.X if isinstance(adata.X, np.ndarray) else adata.X.toarray()
        if gene_ids is None:
            gene_ids = np.array(adata.var["id_in_vocab"])
            assert np.all(gene_ids >= 0)

        class Dataset(torch.utils.data.Dataset):
            def __len__(self):
                return len(counts)

            def __getitem__(self, index):
                nonzero = np.nonzero(counts[index])[0]
                genes = np.insert(gene_ids[nonzero], 0, vocab["<cls>"])
                values = np.insert(counts[index][nonzero], 0, model_configs["pad_value"])
                return {"id": index, "genes": torch.from_numpy(genes).long(), "expressions": torch.from_numpy(values).float()}

        dataset = Dataset()
        collator = DataCollator(do_padding=True, pad_token_id=vocab[model_configs["pad_token"]],
                                pad_value=model_configs["pad_value"], do_mlm=False, do_binning=True,
                                max_length=512, sampling=True, keep_first_n_tokens=1)
        state, sampled = {}, []
        inner = collator._sample_or_truncate_plus_pad

        def recording_sample(genes, expressions, max_len):        # same random call as DataCollator._sample
            n_keep = collator.keep_first_n_tokens
            indices = torch.randperm(len(genes) - n_keep, device=genes.device)[: max_len - n_keep]
            indices = torch.cat([torch.arange(n_keep), indices + n_keep], dim=0)
            state["indices"] = indices.numpy().copy()
            return genes[indices], expressions[indices]

        def recording_outer(genes, expressions, max_len):
            state["indices"] = None
            value = inner(genes, expressions, max_len)
            sampled.append(state["indices"])
            return value

        collator._sample = recording_sample
        collator._sample_or_truncate_plus_pad = recording_outer
        loader = DataLoader(dataset, batch_size=32, sampler=SequentialSampler(dataset), collate_fn=collator,
                            drop_last=False, num_workers=0, pin_memory=True)
        pad = vocab[model_configs["pad_token"]]
        n = len(dataset)
        vocab_mass, input_mass = np.zeros(n), np.zeros(n)
        n_expressed, n_input, verified = np.zeros(n, int), np.zeros(n, int), np.zeros(n, bool)
        hash_ok = rng_ok = forward_rng_free = batches = 0
        count = 0
        for index, batch in enumerate(loader):
            x, expr = batch["gene"], batch["expr"]
            mask = x.eq(pad)
            record = bs.read(job / "batch_store/batches" / f"{index:08d}" / "record.json")
            assert record["ids"] == ids[count:count + len(x)]
            same = bs.input_hash([x, expr, mask]) == record["input_sha256"]
            same_rng = bs.state_hash(bs.capture()) == record["pre_rng_sha256"]
            forward_rng_free += int(bs.state_hash(record["post_rng"]) == record["pre_rng_sha256"])
            hash_ok += int(same); rng_ok += int(same_rng); batches += 1
            for j in range(len(x)):
                cell = count + j
                nonzero = np.nonzero(counts[cell])[0]
                picked = sampled[cell]
                kept = nonzero if picked is None else nonzero[picked[1:] - 1]
                vocab_mass[cell] = counts[cell][nonzero].sum()
                input_mass[cell] = counts[cell][kept].sum()
                n_expressed[cell], n_input[cell] = len(nonzero), len(kept)
                assert n_input[cell] == int((~mask[j]).sum()) - 1
                verified[cell] = same
            count += len(x)
            bs.restore(record["post_rng"])                         # production resume semantics
        assert count == n and len(sampled) == n
        result.update(vocab_mass=vocab_mass, input_mass=input_mass, n_expressed=n_expressed, n_input=n_input, verified=verified,
                      batches=batches, hash_ok=hash_ok, rng_ok=rng_ok, forward_rng_free=forward_rng_free,
                      matched_genes=int(counts.shape[1]))
        raise Done()

    imported["cell_emb"].get_batch_cell_embeddings = replay_loop
    scratch = c.E / "cache/tmp" / f"scgpt_{cohort}_{os.getpid()}"
    scratch.mkdir(parents=True)
    v1.reset_seed()
    torch.set_num_threads(1)
    try:
        v1.scgpt(a, r, scratch, imported, prior)
        raise RuntimeError("Replay loop was not reached")
    except Done:
        pass
    table = pd.DataFrame(dict(cell_id=ids, total_counts=n_counts, vocab_count_share=result["vocab_mass"] / n_counts,
        input_count_share=result["input_mass"] / n_counts, accepted_detected_genes=result["n_expressed"],
        input_genes=result["n_input"], limited=(result["n_expressed"] > 511).astype(int), exact=result["verified"].astype(int)))
    table.to_csv(out / f"retention_scgpt_cp_{cohort}.tsv.gz", sep="\t", index=False, compression={"method": "gzip", "mtime": 0})
    c.write_new(out / f"retention_scgpt_cp_{cohort}.COMPLETE.json", dict(utc=c.now(), cohort=cohort, model="scgpt_cp",
        method="replay of production batch construction, verified against stored per-batch input hashes; no forward pass",
        cells=len(ids), invocation=str(inv), batches=result["batches"], batches_input_hash_equal=result["hash_ok"],
        batches_random_state_equal=result["rng_ok"], batches_where_forward_left_random_state_unchanged=result["forward_rng_free"],
        cells_exact=int(result["verified"].sum()), exact=bool(result["verified"].all()),
        cells_over_length_limit=int((result["n_expressed"] > 511).sum()), matched_genes=result["matched_genes"],
        environment=env_note,
        model_forwards=0, fits=0, code_sha256=c.sha(__file__), output_sha256=c.sha(out / f"retention_scgpt_cp_{cohort}.tsv.gz")))
    print(cohort, "scgpt batches", result["batches"], "hash equal", result["hash_ok"], "rng equal", result["rng_ok"])


if __name__ == "__main__":
    main(sys.argv[1])
