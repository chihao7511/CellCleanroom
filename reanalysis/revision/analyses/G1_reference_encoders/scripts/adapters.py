"""Batch-loop instrumentation; preprocessing and model recipes remain frozen."""
import argparse
import json
from pathlib import Path
import numpy as np


def geneformer_loop(argv, store):
    import torch
    from datasets import load_from_disk
    from transformers import AutoModel
    from cellcleanroom.geneformer_cpu_embed import _pad_batch
    parser = argparse.ArgumentParser()
    for key in ["dataset", "model-dir", "output-npy", "output-meta", "device", "embedding-mode"]:
        parser.add_argument("--" + key, required=True)
    for key in ["batch-size", "torch-threads", "print-every", "layer"]:
        parser.add_argument("--" + key, required=True, type=int)
    args = parser.parse_args(argv)
    assert (args.batch_size, args.torch_threads, args.layer, args.device, args.embedding_mode) == (8, 8, -1, "cpu", "mean")
    dataset = load_from_disk(args.dataset)
    ids = list(dataset["cellcleanroom_cell_id"])
    assert ids == store.ids
    model = AutoModel.from_pretrained(args.model_dir)
    model.eval()
    model.to(torch.device("cpu"))
    pad = int(getattr(model.config, "pad_token_id", 0) or 0)
    result = []
    for start in range(0, len(dataset), 8):
        stop = min(start + 8, len(dataset))
        x, mask = _pad_batch([dataset[i]["input_ids"] for i in range(start, stop)], pad)
        def forward():
            with torch.no_grad():
                out = model(input_ids=x, attention_mask=mask, output_hidden_states=True, return_dict=True)
            hidden = out.hidden_states[-1]
            weights = mask.unsqueeze(-1).to(hidden.dtype)
            primary = ((hidden * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1)).detach().cpu().numpy()
            secondary_hidden = out.hidden_states[-2]
            secondary_weights = mask.unsqueeze(-1).to(secondary_hidden.dtype)
            secondary = ((secondary_hidden * secondary_weights).sum(dim=1) /
                         secondary_weights.sum(dim=1).clamp_min(1)).detach().cpu().numpy()
            return {"primary": primary, "secondary": secondary}
        result.append(store.run(ids[start:stop], [x, mask], forward))
    matrix = np.concatenate(result, axis=0)
    np.save(args.output_npy, matrix)
    meta = {"shape": list(matrix.shape), "batch_size": 8, "layer": -1, "embedding_mode": "mean", "device": "cpu"}
    for column in dataset.column_names:
        if column != "input_ids":
            meta[column] = list(dataset[column])
    Path(args.output_meta).write_text(json.dumps(meta, indent=2) + "\n")
    return 0


def install_geneformer_reference_observer(imported, secondary):
    """Observe the existing forward outputs without changing its primary path."""
    import cellcleanroom.geneformer_cpu_embed as original_module
    original_embed = imported["embed"]
    def observed(argv):
        original_class = original_module.AutoModel
        class ObservedAutoModel:
            @staticmethod
            def from_pretrained(*args, **kwargs):
                model = original_class.from_pretrained(*args, **kwargs)
                def hook(_module, _args, kwargs, output):
                    hidden = output.hidden_states[-2]
                    mask = kwargs["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                    secondary.append(((hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)).detach().cpu().numpy())
                model.register_forward_hook(hook, with_kwargs=True)
                return model
        original_module.AutoModel = ObservedAutoModel
        try:
            return original_embed(argv)
        finally:
            original_module.AutoModel = original_class
    imported["embed"] = observed


def scgpt_loop(adata, cell_embedding_mode="cls", model=None, vocab=None, max_length=1200,
               batch_size=64, model_configs=None, gene_ids=None, use_batch_labels=False, *, store):
    import torch
    from torch.utils.data import DataLoader, SequentialSampler
    from scgpt.data_collator import DataCollator
    assert (cell_embedding_mode, max_length, batch_size, use_batch_labels) == ("cls", 512, 32, False)
    assert not model.training and adata.obs_names.tolist() == store.ids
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
            return {"id": index, "genes": torch.from_numpy(genes).long(),
                    "expressions": torch.from_numpy(values).float()}
    dataset = Dataset()
    collator = DataCollator(do_padding=True, pad_token_id=vocab[model_configs["pad_token"]],
                           pad_value=model_configs["pad_value"], do_mlm=False, do_binning=True,
                           max_length=512, sampling=True, keep_first_n_tokens=1)
    loader = DataLoader(dataset, batch_size=32, sampler=SequentialSampler(dataset),
                        collate_fn=collator, drop_last=False, num_workers=0, pin_memory=True)
    device = next(model.parameters()).device
    assert device.type == "cpu"
    result = np.zeros((len(dataset), model_configs["embsize"]), dtype=np.float32)
    count = 0
    with torch.no_grad(), torch.cuda.amp.autocast(enabled=True):
        for batch in loader:
            x = batch["gene"].to(device)
            expr = batch["expr"].to(device)
            mask = x.eq(vocab[model_configs["pad_token"]])
            def forward():
                return model._encode(x, expr, src_key_padding_mask=mask, batch_labels=None)[:, 0, :].cpu().numpy()
            y = store.run(store.ids[count:count + len(x)], [x, expr, mask], forward)
            result[count:count + len(y)] = y
            count += len(y)
    return result / np.linalg.norm(result, axis=1, keepdims=True)


def uce_loop(adata, name, pe_idx_path, chroms_path, starts_path, shapes_dict, accelerator, args, *, ue, store):
    import torch
    from torch.utils.data import DataLoader
    assert accelerator.num_processes == 1 and args.batch_size == 8 and not args.multi_gpu
    assert not torch.cuda.is_available() and adata.obs_names.tolist() == store.ids
    model = ue.get_eval_model(args).eval().to("cpu")
    model = accelerator.prepare(model)
    dataset = ue.MultiDatasetSentences(sorted_dataset_names=[name], shapes_dict=shapes_dict,
              args=args, npzs_dir=args.dir, dataset_to_protein_embeddings_path=pe_idx_path,
              datasets_to_chroms_path=chroms_path, datasets_to_starts_path=starts_path)
    loader = DataLoader(dataset, batch_size=8, shuffle=False, collate_fn=ue.MultiDatasetSentenceCollator(args),
                        pin_memory=True, num_workers=0)
    loader = accelerator.prepare(loader)
    result = []
    with torch.no_grad():
        for batch in loader:
            ids = [store.ids[int(i)] for i in batch[2].tolist()]
            def forward():
                sentences = batch[0].permute(1, 0).to("cpu")
                sentences = model.pe_embedding(sentences.long())
                sentences = torch.nn.functional.normalize(sentences, dim=2)
                _, embedding = model.forward(sentences, mask=batch[1].to("cpu"))
                accelerator.wait_for_everyone()
                return accelerator.gather_for_metrics(embedding).detach().cpu().numpy()
            result.append(store.run(ids, batch, forward))
    accelerator.wait_for_everyone()
    adata.obsm["X_uce"] = np.vstack(result)
    adata.write(args.dir + f"{name}_uce_adata.h5ad")


def install(model, imported, store):
    if model == "geneformer_v1":
        imported["embed"] = lambda argv: geneformer_loop(argv, store)
    elif model == "scgpt_cp":
        imported["cell_emb"].get_batch_cell_embeddings = lambda *a, **k: scgpt_loop(*a, **k, store=store)
    else:
        ue = imported["ue"]
        ue.run_eval = lambda *a, **k: uce_loop(*a, **k, ue=ue, store=store)
