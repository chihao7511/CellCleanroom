"""Detached serial driver for workstream-D encoder jobs (system python; no science here).

  pipeline_encoders.py gate            four 64-cell skin gate jobs, verification, comparison
  pipeline_encoders.py lung            four lung jobs in fixed order; each needs its gate PASS
One encoder at a time, 8 threads, same environment variables as the skin production launcher.
Existing incomplete jobs are resumed in place at batch level (a new invocation directory each
time; failure records are kept). No automatic retry after a failure.
"""
import fcntl
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c

HOME_PROJECT = Path("/path/to/cellcleanroom_work")  # same prefix string as the skin runs
VERIFY = c.REV / "skin_inference_v1/verify_production.py"
VERIFY_SHA = "932da4b0f3336f516d0e13620f5c8f28a7e28916440942cddef01a1b4016f421"
RECEIPTS = {"gate": c.D / "data/gate/skin64_receipt.json", "lung": c.D / "data/lung/lung_receipt.json"}
STATE = c.D / "status"


def encoder_env():
    cache = c.D / "cache"
    env = dict(os.environ, PYTHONOPTIMIZE="0", PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="8", MKL_NUM_THREADS="8",
               OPENBLAS_NUM_THREADS="8", NUMEXPR_NUM_THREADS="8", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               HF_HOME=str(cache / "huggingface"), HF_DATASETS_CACHE=str(cache / "huggingface/datasets"),
               MPLCONFIGDIR=str(cache / "matplotlib"), NUMBA_CACHE_DIR=str(cache / "numba"), XDG_CACHE_HOME=str(cache / "xdg"))
    return env


def refresh(mode, states, note=""):
    STATE.mkdir(exist_ok=True)
    jobs = {}
    for model in c.MODELS:
        p = c.D / "runs" / f"{mode}_{model}" / "STATUS.json"
        jobs[model] = c.read(p) if p.exists() else None
    c.write_status(STATE / f"encoders_{mode}.json", dict(updated_utc=c.now(), driver_pid=os.getpid(), mode=mode,
        states=states, note=note, jobs=jobs))
    subprocess.run([sys.executable, "-B", str(c.HERE / "status.py")], check=False)


def run_model(mode, model, states):
    job = c.D / "runs" / f"{mode}_{model}"
    receipt = RECEIPTS[mode]
    if not (job / "VERIFIED.json").exists():
        if not (job / "COMPLETE.json").exists():
            invocation = "a" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
            log = c.D / "logs" / f"{mode}_{model}_{invocation}.log"
            cmd = [str(HOME_PROJECT / c.ENVS[model] / "bin/python"), str(c.HERE / "run_encoder_d.py"), "--model", model,
                   "--mode", mode, "--receipt", str(receipt), "--job", str(job), "--invocation", invocation]
            states[model] = "RUNNING"
            tick = time.monotonic()
            with log.open("x") as f:
                proc = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, env=encoder_env(), cwd=str(c.D))
                while proc.poll() is None:
                    refresh(mode, states, note=f"{model} pid {proc.pid} log {log.name}")
                    for _ in range(60):
                        if proc.poll() is not None:
                            break
                        time.sleep(1)
            job.mkdir(exist_ok=True)
            c.write_new(job / f"EXIT_{invocation}.json", dict(model=model, mode=mode, invocation=invocation, command=cmd,
                returncode=proc.returncode, finished_utc=c.now(), driver_wall_seconds=time.monotonic() - tick,
                log=str(log), log_sha256=c.sha(log)))
            if proc.returncode != 0:
                states[model] = f"FAILED_EXIT_{proc.returncode}"
                refresh(mode, states, note=f"{model} failed; see {log.name}; records kept; rerun this driver to resume")
                return False
        states[model] = "VERIFYING"
        refresh(mode, states)
        assert c.sha(VERIFY) == VERIFY_SHA, "Independent verifier changed"
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
        vlog = c.D / "logs" / f"{mode}_{model}_verify_{stamp}.log"
        cmd = [str(HOME_PROJECT / "venv/bin/python"), "-B", str(VERIFY), "--job", str(job), "--receipt", str(receipt),
               "--output", str(job / "VERIFIED.json")]
        with vlog.open("x") as f:
            rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=str(c.D),
                                env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                                         MKL_NUM_THREADS="1")).returncode
        c.write_new(job / f"VERIFY_EXIT_{stamp}.json", dict(command=cmd, returncode=rc, finished_utc=c.now(), log=str(vlog)))
        if rc != 0:
            states[model] = "VERIFICATION_FAILED"
            refresh(mode, states, note=f"{model} verification failed; see {vlog.name}")
            return False
    states[model] = "VERIFIED"
    refresh(mode, states)
    return True


def main(mode):
    assert mode in ("gate", "lung")
    protocol = c.read(c.D / "PROTOCOL.sha256.json")
    assert c.sha(c.D / "PROTOCOL.md") == protocol["sha256"], "Protocol changed after hashing"
    (c.D / "logs").mkdir(exist_ok=True)
    (c.D / "runs").mkdir(exist_ok=True)
    with (c.D / "runs" / "DRIVER.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        states = {m: "PENDING" for m in c.MODELS}
        allowed = list(c.MODELS)
        if mode == "lung":
            gates = sorted((c.D / "results/equivalence_gate").glob("*/GATE.json"))
            assert gates, "Equivalence gate has not been evaluated"
            gate = c.read(gates[-1])
            allowed = gate["passed_models"]
            for m in c.MODELS:
                if m not in allowed:
                    states[m] = "BLOCKED_GATE_NOT_PASSED"
            assert c.read(c.D / "data/lung/MATERIALIZED.json")["status"] == "PASS_MATERIALIZED_AND_INDEPENDENT_SOURCE_REPLAY"
        refresh(mode, states, note="driver started")
        for model in c.MODELS:
            if model not in allowed:
                continue
            if not run_model(mode, model, states):
                if mode == "lung":
                    # A failed encoder stops the queue: no automatic retry, nothing overwritten.
                    refresh(mode, states, note=f"stopped after {model}")
                    sys.exit(2)
        if mode == "gate":
            stamp = "attempt_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
            log = c.D / "logs" / f"gate_compare_{stamp}.log"
            with log.open("x") as f:
                rc = subprocess.run([str(HOME_PROJECT / "venv-geneformer/bin/python"), "-B", str(c.HERE / "05_gate_compare.py"), stamp],
                                    stdout=f, stderr=subprocess.STDOUT, cwd=str(c.D),
                                    env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")).returncode
            refresh(mode, states, note=f"gate comparison exit {rc}; see results/equivalence_gate/{stamp}")
        else:
            refresh(mode, states, note="all allowed encoders verified" if all(states[m] == "VERIFIED" for m in allowed) else "incomplete")


if __name__ == "__main__":
    main(sys.argv[1])
