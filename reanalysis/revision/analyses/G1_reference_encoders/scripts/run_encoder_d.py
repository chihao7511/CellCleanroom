"""Workstream D encoder wrapper (gate and lung jobs use this same file).

Scientific path, unchanged from skin_inference_v1/run_encoder.py:
  * external_inference_v1/run_inference.py (SHA-256 pinned below): validate_input, preflight,
    reset_seed, geneformer / scgpt / uce kernels, validate_output, inventory;
  * byte-identical copies of skin_inference_v1/adapters.py and batch_store.py (SHA-256 pinned):
    batch-loop instrumentation, per-batch immutable store with RNG replay, Geneformer -2 layer
    from the same forward pass.
Removed relative to the skin runner: gates.py (skin-only authorisation / prerequisite files),
the skin registry claim and every GO/authority file.
Added: own job lock, read-only wait on the project's shared model slot, live STATUS.json,
a per-invocation receipt. Record layout is kept so that the unchanged
skin_inference_v1/verify_production.py can verify a finished job.
"""
import argparse
import fcntl
import importlib.util
import json
import os
import shutil
import socket
import sys
import time
import traceback
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
D = HERE.parent
REV = D.parents[1]
ROOT = REV.parents[1]
V1 = REV / "external_inference_v1"
SKIN = REV / "skin_inference_v1"
SLOT = REV / "external_inference_v2/SHARED_MODEL_SLOT.lock"
PINS = {"run_inference.py": "9ea555ab66878ba45d31ad9f21dd4f7dbef386ad84e70bc2a6bfc85017e29cf7",
        "adapters.py": "c1d85150c59ca73b01922ae0dd7628be1e265fcaaef1f29cb3794a4cccc4604c",
        "batch_store.py": "a5bdf4681972d6b7d9fdb761b5284a5caa1cd093013dfe565a5ee34115f6ea08"}
CODE_FILES = ("run_encoder_d.py", "batch_store.py", "adapters.py")
MODELS = ("geneformer_v1", "scgpt_cp", "uce_4l", "uce_33l")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
import numpy as np
from batch_store import BatchStore, read, write, sha, state_hash
import adapters
import common


def code_manifest():
    return {name: sha(HERE / name) for name in CODE_FILES}


def code_digest():
    import hashlib
    return hashlib.sha256(json.dumps(code_manifest(), sort_keys=True).encode()).hexdigest()


def load_v1():
    p = V1 / "run_inference.py"
    if sha(p) != PINS["run_inference.py"]:
        raise ValueError("v1 adapter/preflight changed")
    for name in ("adapters.py", "batch_store.py"):
        if sha(HERE / name) != PINS[name] or sha(SKIN / name) != PINS[name]:
            raise ValueError("Batch-loop code differs from the skin production code: " + name)
    spec = importlib.util.spec_from_file_location("frozen_v1", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def hold(path, mode, wait_seconds, label):
    """Exclusive advisory lock; the file content is never written."""
    handle = open(path, mode)
    start = time.monotonic()
    while True:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return handle
        except BlockingIOError:
            if time.monotonic() - start > wait_seconds:
                raise TimeoutError("Lock busy: " + label)
            time.sleep(30)


def main(args):
    if not __debug__:
        raise RuntimeError("Optimization disables integrity checks; refused")
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        if os.environ.get(key) != "8":
            raise ValueError("Historical thread setting required: " + key + "=8")
    job = common.owned(args.job)
    if job.parent != common.D / "runs":
        raise ValueError("Jobs live directly under runs/")
    receipt_path = Path(args.receipt).resolve()
    receipt_sha = sha(receipt_path)
    v1 = load_v1()
    job.mkdir(exist_ok=True)
    (common.D / "runs").mkdir(exist_ok=True)
    job_lock = hold(job / "JOB.lock", "a", 0, "this job is already running")
    own_slot = hold(common.D / "runs/ENCODER_SLOT.lock", "a", 6 * 3600, "another workstream-D encoder")
    project_slot = hold(SLOT, "rb", 6 * 3600, "project shared model slot")
    if (job / "COMPLETE.json").exists():
        raise ValueError("Completed job cannot be executed again")
    resume = (job / "batch_store/BINDING.json").exists()
    out = job / "invocations" / args.invocation
    out.mkdir(parents=True, exist_ok=False)
    tick = time.monotonic()
    store = None
    status_path = job / "STATUS.json"

    def status(state, **extra):
        common.write_status(status_path, dict(state=state, model=args.model, job=str(job), invocation=args.invocation,
            pid=os.getpid(), host=socket.gethostname(), updated_utc=common.now(), resume=resume,
            elapsed_seconds=time.monotonic() - tick, **extra))

    try:
        status("VALIDATING_INPUT")
        r0 = read(receipt_path)
        a, r, ids = v1.validate_input(r0["input_h5ad"], receipt_path, receipt_sha, args.model)
        pre, imported, prior = v1.preflight(args.model)
        binding = {k: pre[k] for k in ["model", "assets_digest", "code_digest", "environment_digest"]}
        binding.update(input_sha256=r["input_sha256"], receipt_sha256=receipt_sha,
                       v2_code_digest=code_digest(), geneformer_primary_layer=-1 if args.model == "geneformer_v1" else None,
                       geneformer_prespecified_secondary_layer=-2 if args.model == "geneformer_v1" else None)
        write(out / "STARTED.json", {"time": common.now(), "pid": os.getpid(), "binding": binding,
              "preflight": pre, "v2_code_sha256": code_manifest(), "pinned_kernel_sha256": PINS,
              "implementation": "resumable", "mode": args.mode, "cells": len(ids), "resume": resume,
              "argv": sys.argv, "executable": sys.executable,
              "thread_env": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")}})
        snapshot = out / "code_snapshot"
        snapshot.mkdir()
        for name in CODE_FILES:
            shutil.copy2(HERE / name, snapshot / name)
        batch = 32 if args.model == "scgpt_cp" else 8
        total = (len(ids) + batch - 1) // batch
        store = BatchStore(job / "batch_store", binding, ids, batch, v1.MODELS[args.model][1],
                           secondary_dimension=256 if args.model == "geneformer_v1" else None)
        original_run = store.run

        def run_batch(batch_ids, inputs, forward):
            before = store.computed
            x = original_run(batch_ids, inputs, forward)
            event = {"time": common.now(), "batch": store.index - 1, "forward_executed": store.computed > before,
                     "computed": store.computed, "reused": store.reused}
            with (out / "batch_events.jsonl").open("a") as f:
                f.write(json.dumps(event) + "\n")
                f.flush()
                os.fsync(f.fileno())
            if store.index % 25 == 0 or store.index == total:
                print(json.dumps(event), flush=True)
                status("RUNNING", batches_done=store.index, batches_total=total, computed=store.computed, reused=store.reused,
                       cells=len(ids))
            return x

        store.run = run_batch
        adapters.install(args.model, imported, store)
        scratch = out / "work"
        scratch.mkdir()
        status("PREPROCESSING", batches_done=0, batches_total=total, cells=len(ids))
        v1.reset_seed()
        if args.model == "geneformer_v1":
            raw, norm = v1.geneformer(a, r, scratch, imported, prior)
        elif args.model == "scgpt_cp":
            raw, norm = v1.scgpt(a, r, scratch, imported, prior)
        else:
            raw, norm = v1.uce(a, r, scratch, imported, prior, 4 if args.model == "uce_4l" else 33)
        v1.validate_output(norm, ids, ids, v1.MODELS[args.model][1])
        np.save(out / "raw_embedding.npy", raw)
        np.save(out / "embedding.npy", norm)
        write(out / "embedding_cell_ids.json", ids)
        if args.model == "geneformer_v1":
            secondary = np.concatenate(store.secondary, axis=0)
            secondary_l2 = secondary / np.linalg.norm(secondary, axis=1, keepdims=True)
            v1.validate_output(secondary_l2, ids, ids, 256)
            np.save(out / "secondary_layer_minus2_raw.npy", secondary)
            np.save(out / "secondary_layer_minus2_l2.npy", secondary_l2)
            write(out / "SECONDARY_LAYER_MINUS2.json", {"binding": binding, "layer": -2,
                  "pooling": "attention-masked mean", "role": "Prespecified secondary layer-choice control; primary remains -1",
                  "extra_forward_passes": 0, "performance_based_selection": False,
                  "raw_sha256": sha(out / "secondary_layer_minus2_raw.npy"),
                  "l2_sha256": sha(out / "secondary_layer_minus2_l2.npy"),
                  "cell_ids_sha256": sha(out / "embedding_cell_ids.json")})
        with (out / "embedding_cell_ids.txt").open("x") as f:
            f.write("\n".join(ids) + "\n")
        for relative, expected in pre["assets_sha256"].items():
            if sha(ROOT / relative) != expected:
                raise ValueError("Asset changed during execution")
        if sha(r["input_h5ad"]) != r["input_sha256"] or sha(receipt_path) != receipt_sha:
            raise ValueError("Input/receipt changed during execution")
        if code_digest() != binding["v2_code_digest"]:
            raise ValueError("Encoder code changed during execution")
        wall = time.monotonic() - tick
        result = {"status": "COMPLETED_PENDING_INDEPENDENT_VERIFICATION", "time": common.now(), "binding": binding,
                  "model": args.model, "implementation": "resumable", "cells": len(ids),
                  "wall_seconds": wall, "batches": store.finish(),
                  "output_sha256": v1.inventory(out), "scoring_executed": False}
        write(out / "COMPLETE.json", result)
        write(job / "COMPLETE.json", {"invocation": str(out), "completion_sha256": sha(out / "COMPLETE.json")})
        names = ["embedding.npy", "raw_embedding.npy", "embedding_cell_ids.json", "embedding_cell_ids.txt"]
        if args.model == "geneformer_v1":
            names += ["secondary_layer_minus2_l2.npy", "secondary_layer_minus2_raw.npy"]
        write(job / ("RECEIPT_" + args.invocation + ".json"), {"model": args.model, "mode": args.mode, "invocation": str(out),
              "exit_code": 0, "finished_utc": common.now(), "wall_seconds_this_invocation": wall, "cells": len(ids),
              "resumed": resume, "batches": {k: v for k, v in result["batches"].items() if k != "committed_sha256"},
              "inputs": {"input_h5ad": r["input_h5ad"], "input_sha256": r["input_sha256"],
                         "receipt": str(receipt_path), "receipt_sha256": receipt_sha},
              "outputs_sha256": {n: sha(out / n) for n in names}, "binding": binding,
              "threads": 8, "seed": 0, "device": "cpu", "host": socket.gethostname()})
        status("COMPLETE_PENDING_VERIFICATION", batches_done=total, batches_total=total, computed=store.computed,
               reused=store.reused, cells=len(ids), wall_seconds=wall)
        print(json.dumps({k: v for k, v in result.items() if k not in ("output_sha256", "batches")}), flush=True)
    except BaseException:
        text = traceback.format_exc()
        write(out / "FAILED.json", {"time": common.now(), "traceback": text, "partial_retained": True,
              "completed_batches": store.index if store else 0, "wall_seconds": time.monotonic() - tick})
        try:
            status("FAILED", error=text.strip().splitlines()[-1][:500], batches_done=store.index if store else 0)
        except Exception:
            pass
        raise
    finally:
        for handle in (project_slot, own_slot, job_lock):
            handle.close()
    return 0


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=MODELS, required=True)
    p.add_argument("--mode", choices=["gate", "lung"], required=True)
    p.add_argument("--receipt", type=Path, required=True)
    p.add_argument("--job", type=Path, required=True)
    p.add_argument("--invocation", required=True)
    sys.exit(main(p.parse_args()))
