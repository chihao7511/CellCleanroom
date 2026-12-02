"""Detached serial driver for the G1 encoder jobs (system python; no science here).

Adapted from D_lung_encoders/scripts/pipeline_encoders.py. Differences, all non-scientific: receipt paths, job names
(`gate_<model>`, `ref_<model>`), the gate comparison script, the status writer, and the stop rule in gate mode.
The encoder wrapper (run_encoder_d.py), adapters.py, batch_store.py and common.py are byte-identical copies of D's.

  pipeline_encoders.py gate     four 64-cell lung-prefix gate jobs, verification, comparison with D's stored embeddings
  pipeline_encoders.py ref      four reference-panel jobs in fixed order; each needs its gate PASS
One encoder at a time, 8 threads, same environment variables as D. Incomplete jobs resume at batch level in a new
invocation directory; failure records are kept. No automatic retry after a failure.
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
import common as c          # byte-identical copy of D's common.py; c.D resolves to this workstream's directory

G1 = c.D
HOME_PROJECT = Path("/path/to/cellcleanroom_work")  # same prefix string as the skin and D runs
VERIFY = c.REV / "skin_inference_v1/verify_production.py"
VERIFY_SHA = "932da4b0f3336f516d0e13620f5c8f28a7e28916440942cddef01a1b4016f421"
RECEIPTS = {"gate": G1 / "data/gate/lung64_receipt.json", "ref": G1 / "data/reference/reference_receipt.json"}
WRAPPER_MODE = {"gate": "gate", "ref": "lung"}      # the unchanged wrapper accepts only gate|lung; "lung" = production job
D_PINS = {"run_encoder_d.py": "35be7f5855ef57f31104ac6048335e43a5bd8fceea05e8979ec1cdd65e60bfe4",
          "adapters.py": "c1d85150c59ca73b01922ae0dd7628be1e265fcaaef1f29cb3794a4cccc4604c",
          "batch_store.py": "a5bdf4681972d6b7d9fdb761b5284a5caa1cd093013dfe565a5ee34115f6ea08",
          "common.py": "6080712996b12665aad772ca4db6348f43a70240f098e2d29b5c5d4e6127d802"}
STATE = G1 / "status"


def encoder_env():
    cache = G1 / "cache"
    return dict(os.environ, PYTHONOPTIMIZE="0", PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="8", MKL_NUM_THREADS="8",
                OPENBLAS_NUM_THREADS="8", NUMEXPR_NUM_THREADS="8", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                HF_HOME=str(cache / "huggingface"), HF_DATASETS_CACHE=str(cache / "huggingface/datasets"),
                MPLCONFIGDIR=str(cache / "matplotlib"), NUMBA_CACHE_DIR=str(cache / "numba"), XDG_CACHE_HOME=str(cache / "xdg"))


def refresh(mode, states, note=""):
    STATE.mkdir(exist_ok=True)
    jobs = {}
    for model in c.MODELS:
        p = G1 / "runs" / f"{mode}_{model}" / "STATUS.json"
        try:
            jobs[model] = c.read(p) if p.exists() else None
        except Exception as e:
            jobs[model] = {"unreadable": str(e)}
    c.write_status(STATE / f"encoders_{mode}.json", dict(updated_utc=c.now(), driver_pid=os.getpid(), mode=mode,
        cpu_affinity=sorted(os.sched_getaffinity(0)), states=states, note=note, jobs=jobs))
    subprocess.run([sys.executable, "-B", str(c.HERE / "status.py")], check=False)


def run_model(mode, model, states):
    job = G1 / "runs" / f"{mode}_{model}"
    receipt = RECEIPTS[mode]
    if not (job / "VERIFIED.json").exists():
        if not (job / "COMPLETE.json").exists():
            invocation = "a" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
            log = G1 / "logs" / f"{mode}_{model}_{invocation}.log"
            cmd = [str(HOME_PROJECT / c.ENVS[model] / "bin/python"), str(c.HERE / "run_encoder_d.py"), "--model", model,
                   "--mode", WRAPPER_MODE[mode], "--receipt", str(receipt), "--job", str(job), "--invocation", invocation]
            states[model] = "RUNNING"
            tick = time.monotonic()
            with log.open("x") as f:
                proc = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, env=encoder_env(), cwd=str(G1))
                while proc.poll() is None:
                    refresh(mode, states, note=f"{model} pid {proc.pid} log {log.name}")
                    for _ in range(60):
                        if proc.poll() is not None:
                            break
                        time.sleep(1)
            job.mkdir(exist_ok=True)
            c.write_new(job / f"EXIT_{invocation}.json", dict(model=model, mode=mode, invocation=invocation, command=cmd,
                returncode=proc.returncode, finished_utc=c.now(), driver_wall_seconds=time.monotonic() - tick,
                cpu_affinity=sorted(os.sched_getaffinity(0)), log=str(log), log_sha256=c.sha(log)))
            if proc.returncode != 0:
                states[model] = f"FAILED_EXIT_{proc.returncode}"
                refresh(mode, states, note=f"{model} failed; see {log.name}; records kept; rerun this driver to resume")
                return False
        states[model] = "VERIFYING"
        refresh(mode, states)
        assert c.sha(VERIFY) == VERIFY_SHA, "Independent verifier changed"
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
        vlog = G1 / "logs" / f"{mode}_{model}_verify_{stamp}.log"
        cmd = [str(HOME_PROJECT / "venv/bin/python"), "-B", str(VERIFY), "--job", str(job), "--receipt", str(receipt),
               "--output", str(job / "VERIFIED.json")]
        with vlog.open("x") as f:
            rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=str(G1),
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
    assert mode in ("gate", "ref")
    protocol = c.read(G1 / "PROTOCOL.sha256.json")
    assert c.sha(G1 / "PROTOCOL.md") == protocol["sha256"], "Protocol changed after hashing"
    for name, digest in D_PINS.items():
        assert c.sha(c.HERE / name) == digest, "Encoder wrapper file differs from workstream D: " + name
    assert c.read(G1 / "data/MATERIALIZED.json")["status"] == "PASS_MATERIALIZED"
    (G1 / "logs").mkdir(exist_ok=True)
    (G1 / "runs").mkdir(exist_ok=True)
    with (G1 / "runs" / "DRIVER.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        states = {m: "PENDING" for m in c.MODELS}
        allowed = list(c.MODELS)
        if mode == "ref":
            gates = sorted((G1 / "results/equivalence_gate").glob("*/GATE.json"))
            assert gates, "Equivalence gate has not been evaluated"
            allowed = c.read(gates[-1])["passed_models"]
            for m in c.MODELS:
                if m not in allowed:
                    states[m] = "BLOCKED_GATE_NOT_PASSED"
        refresh(mode, states, note="driver started")
        for model in c.MODELS:
            if model not in allowed:
                continue
            if not run_model(mode, model, states):
                refresh(mode, states, note=f"stopped after {model}")   # no automatic retry, nothing overwritten
                sys.exit(2)
        if mode == "gate":
            stamp = "attempt_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
            log = G1 / "logs" / f"gate_compare_{stamp}.log"
            with log.open("x") as f:
                rc = subprocess.run([str(HOME_PROJECT / "venv-geneformer/bin/python"), "-B", str(c.HERE / "02_gate_compare.py"), stamp],
                                    stdout=f, stderr=subprocess.STDOUT, cwd=str(G1),
                                    env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")).returncode
            refresh(mode, states, note=f"gate comparison exit {rc}; see results/equivalence_gate/{stamp}")
        else:
            refresh(mode, states, note="all allowed encoders verified" if all(states[m] == "VERIFIED" for m in allowed) else "incomplete")


if __name__ == "__main__":
    main(sys.argv[1])
