"""Immutable per-batch CPU outputs with exact sampler/forward RNG replay."""
import hashlib
import json
import os
from pathlib import Path
import random
import traceback
import uuid

import numpy as np
import torch


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def state_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def capture():
    n = np.random.get_state()
    return {"python": random.getstate(), "numpy": [n[0], n[1].tolist(), int(n[2]), int(n[3]), float(n[4])],
            "torch_cpu": torch.get_rng_state().tolist()}


def restore(state):
    def tuples(x):
        return tuple(map(tuples, x)) if isinstance(x, (list, tuple)) else x
    random.setstate(tuples(state["python"]))
    n = state["numpy"]
    np.random.set_state((n[0], np.asarray(n[1], np.uint32), n[2], n[3], n[4]))
    torch.set_rng_state(torch.tensor(state["torch_cpu"], dtype=torch.uint8))


def write(path, value):
    with Path(path).open("x") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())


def read(path):
    return json.loads(Path(path).read_text())


def input_hash(value):
    h = hashlib.sha256()
    def visit(v):
        if isinstance(v, torch.Tensor):
            v = v.detach().cpu().contiguous().numpy()
        if isinstance(v, np.ndarray):
            if v.dtype.hasobject:
                raise ValueError("Object-valued batch inputs forbidden")
            h.update(state_hash(["array", str(v.dtype), list(v.shape)]).encode())
            h.update(np.ascontiguousarray(v).tobytes())
        elif isinstance(v, dict):
            h.update(b"dict")
            for k in sorted(v):
                visit(k)
                visit(v[k])
        elif isinstance(v, (list, tuple)):
            h.update(state_hash(["sequence", len(v)]).encode())
            for item in v:
                visit(item)
        else:
            h.update(state_hash(v).encode())
    visit(value)
    return h.hexdigest()


def sync_dir(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


class BatchStore:
    def __init__(self, path, binding, ids, batch_size, dimension, secondary_dimension=None):
        self.path, self.ids = Path(path), list(ids)
        self.batch_size, self.dimension = batch_size, dimension
        self.secondary_dimension, self.secondary = secondary_dimension, []
        self.index = self.computed = self.reused = 0
        self.path.mkdir(parents=True, exist_ok=True)
        (self.path / "batches").mkdir(exist_ok=True)
        (self.path / "pending").mkdir(exist_ok=True)
        header = {"schema": "encoder_batch_store.v2", "binding": binding, "ids_sha256": state_hash(ids),
                  "cells": len(ids), "batch_size": batch_size, "dimension": dimension,
                  "secondary_dimension": secondary_dimension}
        p = self.path / "BINDING.json"
        if p.exists():
            if read(p) != header:
                raise ValueError("Input, code, environment, IDs or batch geometry changed")
        else:
            write(p, header)
        self.binding_sha = sha(p)
        existing = sorted(p.name for p in (self.path / "batches").iterdir())
        if existing != [f"{i:08d}" for i in range(len(existing))]:
            raise ValueError("Noncontiguous committed batch inventory")

    def run(self, ids, inputs, forward):
        start = self.index * self.batch_size
        expected = self.ids[start:start + self.batch_size]
        if not expected or list(ids) != expected:
            raise ValueError("Batch identities/order/geometry differ from frozen stream")
        inp, pre = input_hash(inputs), capture()
        target = self.path / "batches" / f"{self.index:08d}"
        if target.exists():
            commit = read(target / "COMMIT.json")
            required = {"embedding.npy", "record.json"}
            if self.secondary_dimension:
                required.add("secondary_embedding.npy")
            if set(commit) != required:
                raise ValueError("Incomplete atomic primary/secondary commit")
            if any(sha(target / p) != h for p, h in commit.items()):
                raise ValueError("Committed batch checksum mismatch")
            r = read(target / "record.json")
            if (r["input_sha256"] != inp or r["binding_sha256"] != self.binding_sha
                    or r["ids"] != list(ids) or r["pre_rng_sha256"] != state_hash(pre)):
                raise ValueError("Replayed batch input or RNG differs; do not recompute")
            x = np.load(target / "embedding.npy", allow_pickle=False)
            self.validate(x, len(ids))
            if self.secondary_dimension:
                secondary = np.load(target / "secondary_embedding.npy", allow_pickle=False)
                self.validate(secondary, len(ids), self.secondary_dimension)
            restore(r["post_rng"])
            self.reused += 1
        else:
            pending = self.path / "pending" / (f"{self.index:08d}_" + uuid.uuid4().hex)
            pending.mkdir()
            try:
                result = forward()
                if self.secondary_dimension:
                    if not isinstance(result, dict) or set(result) != {"primary", "secondary"}:
                        raise ValueError("Both predeclared layers required in one forward")
                    x, secondary = np.asarray(result["primary"]), np.asarray(result["secondary"])
                    self.validate(secondary, len(ids), self.secondary_dimension)
                else:
                    x = np.asarray(result)
                self.validate(x, len(ids))
                post = capture()
                with (pending / "embedding.npy").open("xb") as f:
                    np.save(f, x, allow_pickle=False)
                    f.flush()
                    os.fsync(f.fileno())
                if self.secondary_dimension:
                    with (pending / "secondary_embedding.npy").open("xb") as f:
                        np.save(f, secondary, allow_pickle=False)
                        f.flush()
                        os.fsync(f.fileno())
                write(pending / "record.json", {"batch_index": self.index, "ids": list(ids),
                      "input_sha256": inp, "binding_sha256": self.binding_sha,
                      "pre_rng_sha256": state_hash(pre), "post_rng": post})
                files = ["embedding.npy", "record.json"] + (["secondary_embedding.npy"] if self.secondary_dimension else [])
                write(pending / "COMMIT.json", {p: sha(pending / p) for p in files})
                sync_dir(pending)
                if target.exists():
                    raise FileExistsError("Concurrent batch commit; caller must hold job lock")
                os.rename(pending, target)
                sync_dir(target.parent)
                self.computed += 1
            except BaseException:
                if pending.exists():
                    write(pending / "FAILED.json", {"traceback": traceback.format_exc(), "partial_retained": True})
                raise
        self.index += 1
        if self.secondary_dimension:
            self.secondary.append(secondary)
        return x

    def validate(self, x, rows, dimension=None):
        if x.shape != (rows, dimension or self.dimension) or x.dtype.kind != "f" or not np.isfinite(x).all():
            raise ValueError("Invalid batch embeddings")
        if np.any(np.linalg.norm(x, axis=1) == 0):
            raise ValueError("Zero embedding row")

    def finish(self):
        total = (len(self.ids) + self.batch_size - 1) // self.batch_size
        if self.index != total:
            raise ValueError("Not all frozen batches consumed")
        return {"cells": len(self.ids), "batches": total, "computed_batches": self.computed,
                "reused_batches": self.reused, "binding_sha256": self.binding_sha,
                "committed_sha256": {p.name: sha(p / "COMMIT.json") for p in sorted((self.path / "batches").iterdir())}}
