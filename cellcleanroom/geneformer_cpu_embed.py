"""Extract Geneformer cell embeddings on CPU or MPS from a tokenized dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from datasets import load_from_disk
from transformers import AutoModel


def _device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _pad_batch(batch_ids: list[list[int]], pad_token_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    max_len = max(len(ids) for ids in batch_ids)
    input_ids = torch.full((len(batch_ids), max_len), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((len(batch_ids), max_len), dtype=torch.long)
    for row, ids in enumerate(batch_ids):
        ids_tensor = torch.tensor(ids, dtype=torch.long)
        input_ids[row, : len(ids)] = ids_tensor
        attention_mask[row, : len(ids)] = 1
    return input_ids, attention_mask


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--output-npy", required=True)
    parser.add_argument("--output-meta", required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--print-every", type=int, default=25)
    parser.add_argument("--torch-threads", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--layer", type=int, default=-1)
    parser.add_argument("--embedding-mode", choices=["mean", "cls"], default="mean")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)

    dataset = load_from_disk(args.dataset)
    if args.limit > 0:
        dataset = dataset.select(range(min(args.limit, len(dataset))))
    device = _device(args.device)
    if args.torch_threads > 0:
        torch.set_num_threads(args.torch_threads)
    model = AutoModel.from_pretrained(args.model_dir)
    model.eval()
    model.to(device)
    pad_token_id = int(getattr(model.config, "pad_token_id", 0) or 0)

    embeddings: list[np.ndarray] = []
    n = len(dataset)
    for start in range(0, n, args.batch_size):
        stop = min(start + args.batch_size, n)
        input_ids_list = [dataset[i]["input_ids"] for i in range(start, stop)]
        input_ids, attention_mask = _pad_batch(input_ids_list, pad_token_id)
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)
        with torch.no_grad():
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
                return_dict=True,
            )
        hidden = outputs.hidden_states[args.layer]
        if args.embedding_mode == "cls":
            batch_emb = hidden[:, 0, :]
        else:
            mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
            batch_emb = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
        embeddings.append(batch_emb.detach().cpu().numpy())
        if args.print_every > 0 and ((start // args.batch_size) + 1) % args.print_every == 0:
            print(f"Embedded {stop}/{n}", flush=True)

    matrix = np.concatenate(embeddings, axis=0)
    out_npy = Path(args.output_npy)
    out_npy.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_npy, matrix)

    metadata = {
        "dataset": args.dataset,
        "model_dir": args.model_dir,
        "output_npy": args.output_npy,
        "shape": [int(matrix.shape[0]), int(matrix.shape[1])],
        "batch_size": args.batch_size,
        "layer": args.layer,
        "embedding_mode": args.embedding_mode,
        "device": str(device),
        "columns": list(dataset.column_names),
    }
    for column in dataset.column_names:
        if column != "input_ids":
            try:
                metadata[column] = [dataset[i][column] for i in range(len(dataset))]
            except Exception:
                pass
    Path(args.output_meta).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output_meta).write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Wrote Geneformer embeddings {matrix.shape} to {out_npy}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
