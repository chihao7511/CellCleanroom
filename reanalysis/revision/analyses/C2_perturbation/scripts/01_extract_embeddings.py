#!/usr/bin/env python
"""C2 step 01 - extract frozen, context-free gene representations from the manuscript checkpoints.

Read-only access to checkpoint files; nothing is trained and no model forward pass over cells is run.
Outputs (data/embeddings/*.npz: keys `genes` (str) and `emb` (float32)) and EMBEDDING_RECEIPT.json.

 scGPT CP      : encoder.embedding.weight -> LayerNorm(encoder.enc_norm)   (== scgpt GeneEncoder.forward,
                 the call `model.encoder(gene_ids)` used by Ahlmann-Eltze et al. extract_gene_embedding_scgpt.py)
 Geneformer    : bert.embeddings.word_embeddings.weight (static token embedding), keyed by Ensembl ID (gc30M dict)
 UCE (input)   : ESM2 protein embedding per gene symbol as shipped with uce-model (shared by 4- and 33-layer models)
 UCE 4L / 33L  : model-specific token encoder applied to the L2-normalised ESM2 vector,
                 LayerNorm(GELU(Linear(x)))  == `TransformerModel.encoder` of uce/model.py (without sqrt(d_model) scale
                 and positional encoding, which are gene-independent / position-dependent)
"""
import sys, os, json, hashlib, pickle, time, platform
import numpy as np
import torch
from safetensors import safe_open

P = "/path/to/cellcleanroom_work"
C = P + "/work/revision/C2_perturbation"
OUT = C + "/data/embeddings"
os.makedirs(OUT, exist_ok=True)
torch.set_num_threads(8)

FILES = {
    "geneformer_model": P + "/external/Geneformer_V1_10M/Geneformer-V1-10M/model.safetensors",
    "geneformer_token_dict": P + "/external/Geneformer_code/geneformer/gene_dictionaries_30m/token_dictionary_gc30M.pkl",
    "geneformer_name_id_dict": P + "/external/Geneformer_code/geneformer/gene_dictionaries_30m/gene_name_id_dict_gc30M.pkl",
    "scgpt_model": P + "/outputs/scgpt_checkpoints/scGPT_CP/best_model.pt",
    "scgpt_vocab": P + "/outputs/scgpt_checkpoints/scGPT_CP/vocab.json",
    "scgpt_args": P + "/outputs/scgpt_checkpoints/scGPT_CP/args.json",
    "uce_4l_model": P + "/work/uce_repair_v2_20261005/model_files/4layer_model.torch",
    "uce_33l_model": P + "/work/uce_repair_v2_20261005/model_files/33l_8ep_1024t_1280.torch",
    "uce_all_tokens": P + "/work/uce_repair_v2_20261005/model_files/all_tokens.torch",
    "uce_human_esm2": P + "/work/uce_repair_v2_20261005/model_files/protein_embeddings/Homo_sapiens.GRCh38.gene_symbol_to_embedding_ESM2.pt",
    "uce_species_offsets": P + "/work/uce_repair_v2_20261005/model_files/species_offsets.pkl",
}
RECORDED = {  # hashes recorded in R/provenance_validation_v2/CHECKPOINT_BINDINGS.json
    "geneformer_model": "a5e33a757431643b3697de7ef6127950cdc49e06e58d4266b3a3ab191b683f14",
    "uce_33l_model": "3f458726196308e171611ed28394b55865708749f82af68cfd7771d5dfee661e",
}

def sha256(path, buf=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(buf)
            if not b:
                break
            h.update(b)
    return h.hexdigest()

rec = {"created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "inputs": {}, "outputs": {}, "checks": {},
       "versions": {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__}}
for k, p in FILES.items():
    s = sha256(p)
    rec["inputs"][k] = {"path": p, "bytes": os.path.getsize(p), "sha256": s}
    if k in RECORDED:
        rec["inputs"][k]["recorded_sha256"] = RECORDED[k]
        rec["inputs"][k]["matches_recorded"] = (s == RECORDED[k])
        assert s == RECORDED[k], f"hash mismatch for {k}"
    print(k, s, flush=True)

def save(name, genes, emb, note):
    genes = np.asarray(genes, dtype=str)
    emb = np.asarray(emb, dtype=np.float32)
    assert emb.shape[0] == len(genes) and len(set(genes.tolist())) == len(genes)
    assert np.isfinite(emb).all()
    path = f"{OUT}/{name}.npz"
    np.savez(path, genes=genes, emb=emb)
    rec["outputs"][name] = {"path": path, "n_genes": int(len(genes)), "dim": int(emb.shape[1]), "sha256": sha256(path),
                            "note": note, "mean_row_norm": float(np.linalg.norm(emb, axis=1).mean())}
    print("saved", name, emb.shape, flush=True)

# ---------------- scGPT CP ----------------
sd = torch.load(FILES["scgpt_model"], map_location="cpu", weights_only=True)
vocab = json.load(open(FILES["scgpt_vocab"]))
W = sd["encoder.embedding.weight"].float()
assert W.shape[0] == len(vocab) == max(vocab.values()) + 1
ln = torch.nn.LayerNorm(W.shape[1])  # default eps 1e-5 as in scgpt GeneEncoder
ln.weight.data = sd["encoder.enc_norm.weight"].float(); ln.bias.data = sd["encoder.enc_norm.bias"].float()
with torch.no_grad():
    E = ln(W).numpy()
toks = sorted(vocab.items(), key=lambda kv: kv[1])
keep = [(g, i) for g, i in toks if not (g.startswith("<") and g.endswith(">"))]
save("scgpt_cp", [g for g, _ in keep], E[[i for _, i in keep]],
     "LayerNorm(encoder.enc_norm)(encoder.embedding.weight); special tokens removed; key = gene symbol (vocab.json)")
rec["checks"]["scgpt_n_special_tokens_removed"] = len(toks) - len(keep)
del sd, W, E

# ---------------- Geneformer V1-10M ----------------
with safe_open(FILES["geneformer_model"], "pt") as f:
    WE = f.get_tensor("bert.embeddings.word_embeddings.weight").float().numpy()
tok = pickle.load(open(FILES["geneformer_token_dict"], "rb"))
assert WE.shape[0] == len(tok) == 25426
ens = [(g, i) for g, i in sorted(tok.items(), key=lambda kv: kv[1]) if g.startswith("ENSG")]
save("geneformer_v1_10m", [g for g, _ in ens], WE[[i for _, i in ens]],
     "bert.embeddings.word_embeddings.weight rows; key = Ensembl gene ID (token_dictionary_gc30M.pkl)")
name2id = pickle.load(open(FILES["geneformer_name_id_dict"], "rb"))
json.dump({k: v for k, v in name2id.items()}, open(f"{OUT}/geneformer_gc30M_symbol_to_ensembl.json", "w"))
rec["outputs"]["geneformer_gc30M_symbol_to_ensembl"] = {"path": f"{OUT}/geneformer_gc30M_symbol_to_ensembl.json",
    "n": len(name2id), "sha256": sha256(f"{OUT}/geneformer_gc30M_symbol_to_ensembl.json")}

# ---------------- UCE ----------------
d = torch.load(FILES["uce_human_esm2"], map_location="cpu", weights_only=True)
genes = list(d.keys())
X = torch.stack([d[g].float() for g in genes])
save("uce_esm2_input", genes, X.numpy(), "ESM2 protein embedding per human gene symbol as shipped with uce-model (5120-d); "
     "identical input for the 4-layer and 33-layer UCE checkpoints")
# check that the shipped dict equals the rows of all_tokens.torch that the model actually indexes for human genes
try:
    offs = pickle.load(open(FILES["uce_species_offsets"], "rb"))
    allt = torch.load(FILES["uce_all_tokens"], map_location="cpu", weights_only=True)
    o = int(offs["human"])
    blk = allt[o:o + len(genes)].float()
    rec["checks"]["uce_all_tokens_shape"] = list(allt.shape)
    rec["checks"]["uce_human_offset"] = o
    rec["checks"]["uce_esm2_dict_equals_all_tokens_human_block_maxabsdiff"] = float((blk - X).abs().max())
    del allt, blk
except Exception as e:  # recorded, not fatal
    rec["checks"]["uce_all_tokens_check_error"] = repr(e)

Xn = torch.nn.functional.normalize(X, dim=1)
for tag, key in (("uce4l_token_encoder", "uce_4l_model"), ("uce33l_token_encoder", "uce_33l_model")):
    sd = torch.load(FILES[key], map_location="cpu", weights_only=True)
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    pre = "module." if any(k.startswith("module.") for k in sd) else ""
    ks = [k for k in sd if k.startswith(pre + "encoder.")]
    rec["checks"][tag + "_encoder_keys"] = {k: list(sd[k].shape) for k in ks}
    rec["checks"][tag + "_n_transformer_layers"] = len({k.split(".layers.")[1].split(".")[0] for k in sd if ".layers." in k})
    lin_w, lin_b = sd[pre + "encoder.0.weight"].float(), sd[pre + "encoder.0.bias"].float()
    ln_w, ln_b = sd[pre + "encoder.2.weight"].float(), sd[pre + "encoder.2.bias"].float()
    with torch.no_grad():
        h = torch.nn.functional.gelu(Xn @ lin_w.T + lin_b)
        h = torch.nn.functional.layer_norm(h, (h.shape[1],), ln_w, ln_b, 1e-5)
    save(tag, genes, h.numpy(), f"LayerNorm(GELU(Linear(L2normalize(ESM2)))) with `encoder.*` weights of {os.path.basename(FILES[key])}")
    del sd

json.dump(rec, open(f"{OUT}/EMBEDDING_RECEIPT.json", "w"), indent=1)
print("DONE")
