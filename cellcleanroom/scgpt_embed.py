"""Generate scGPT embeddings from an H5AD file.

This module is intended to run inside a separate scGPT environment.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np


def _patch_legacy_torchtext_vocab() -> None:
    """Patch torchtext 0.6 so scGPT's newer vocabulary calls still work."""
    from collections import Counter

    import torchtext.vocab as torch_vocab
    from torchtext.vocab import Vocab

    if not hasattr(torch_vocab, "vocab"):

        def vocab(ordered_dict, min_freq=1):
            counter = Counter(
                {
                    token: freq
                    for token, freq in ordered_dict.items()
                    if freq >= min_freq
                }
            )
            built = Vocab(counter, specials=[])
            built.vocab = counter
            return built

        torch_vocab.vocab = vocab

    def rebuild_stoi(vocab_obj) -> None:
        vocab_obj.stoi.clear()
        for idx, token in enumerate(vocab_obj.itos):
            vocab_obj.stoi[token] = idx

    if not hasattr(Vocab, "insert_token"):

        def insert_token(self, token, index):
            if token in self.stoi:
                self.itos.pop(self.stoi[token])
            self.itos.insert(index, token)
            rebuild_stoi(self)

        Vocab.insert_token = insert_token

    if not hasattr(Vocab, "append_token"):

        def append_token(self, token):
            if token not in self.stoi:
                self.itos.append(token)
                rebuild_stoi(self)

        Vocab.append_token = append_token

    if not hasattr(Vocab, "set_default_index"):

        def set_default_index(self, index):
            self._default_index = index
            self._default_unk_index = index

        Vocab.set_default_index = set_default_index

    if not hasattr(Vocab, "get_stoi"):
        Vocab.get_stoi = lambda self: dict(self.stoi)

    if not hasattr(Vocab, "get_itos"):
        Vocab.get_itos = lambda self: list(self.itos)

    Vocab.__contains__ = lambda self, token: token in self.stoi

    def lookup_many(self, tokens):
        default = getattr(self, "_default_index", None)
        return [self.stoi.get(token, default) for token in tokens]

    Vocab.__call__ = lookup_many


def _patch_platform_compatibility() -> None:
    os.sched_getaffinity = lambda _pid: set()


def _embed_with_compatible_return(
    embed_data,
    h5ad: str,
    model_dir: str,
    *,
    gene_col: str,
    max_length: int,
    batch_size: int,
    device: str,
):
    """Return embeddings without scGPT's legacy AnnData(dtype=...) wrapper."""
    return embed_data(
        h5ad,
        model_dir,
        gene_col=gene_col,
        max_length=max_length,
        batch_size=batch_size,
        device=device,
        use_fast_transformer=False,
        return_new_adata=False,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--h5ad", required=True)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--output-npy", required=True)
    parser.add_argument("--output-meta", required=True)
    parser.add_argument("--gene-col", default="gene_symbols")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=1200)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)

    _patch_legacy_torchtext_vocab()
    _patch_platform_compatibility()
    from scgpt.tasks import embed_data

    output_npy = Path(args.output_npy)
    output_npy.parent.mkdir(parents=True, exist_ok=True)
    adata = _embed_with_compatible_return(
        embed_data,
        args.h5ad,
        args.model_dir,
        gene_col=args.gene_col,
        max_length=args.max_length,
        batch_size=args.batch_size,
        device=args.device,
    )
    if "X_scGPT" in adata.obsm:
        embeddings = np.asarray(adata.obsm["X_scGPT"], dtype=np.float32)
    else:
        embeddings = np.asarray(adata.X, dtype=np.float32)
    np.save(output_npy, embeddings)
    Path(args.output_meta).write_text(
        json.dumps(
            {
                "h5ad": args.h5ad,
                "model_dir": args.model_dir,
                "gene_col": args.gene_col,
                "batch_size": args.batch_size,
                "max_length": args.max_length,
                "device": args.device,
                "shape": list(embeddings.shape),
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    print(f"Wrote scGPT embeddings {embeddings.shape} to {output_npy}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
