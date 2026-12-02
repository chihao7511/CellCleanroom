"""Detached, resumable driver of workstream E3 (no science here).

Order (protocol section 7): per-cell input masks (replay, no fit) and the all-ones gate fits -> gate per cohort
-> masked fits of cohorts that passed and of masks that passed their own gate -> analysis -> receipt.
At most 10 cores in total, every worker pinned to its own core(s); a finished unit is never run again.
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
import e3common as c

MAX_CORES = 10
STATE = c.RESULTS / "driver"
LOGS = c.BASE / "logs"
SIZE = {"blood": 2.4, "skin": 1.3, "lung": 1.0}
MASK_SCRIPT = {"geneformer_v1": (c.PY, "mask_geneformer.py"), "scgpt_cp": (c.PY_SCGPT, "mask_scgpt.py"), "uce": (c.PY_UCE, "mask_uce.py")}


def pick_cores():
    """The 10 least busy physical cores (both hyperthreads idle), preferring one NUMA node; measured over 3 s."""
    def snap():
        rows = {}
        for line in Path("/proc/stat").read_text().splitlines():
            if line.startswith("cpu") and line[3].isdigit():
                p = line.split()
                v = list(map(int, p[1:9]))
                rows[int(p[0][3:])] = (sum(v), v[3] + v[4])
        return rows
    a = snap(); time.sleep(3); b = snap()
    busy = {k: 1 - (b[k][1] - a[k][1]) / max(1, b[k][0] - a[k][0]) for k in a}
    allowed = os.sched_getaffinity(0)
    physical = [k for k in sorted(busy) if k < 96 and k in allowed and (k + 96) in busy]
    load = {k: max(busy[k], busy[k + 96]) for k in physical}
    nodes = {n: [k for k in physical if k // 24 == n] for n in range(4)}
    free = {n: [k for k in ks if load[k] < 0.05] for n, ks in nodes.items()}
    best = max(free, key=lambda n: (len(free[n]), -n))
    chosen = free[best][-MAX_CORES:] if len(free[best]) >= MAX_CORES else sorted(physical, key=lambda k: (load[k], k))[:MAX_CORES]
    return sorted(chosen), {str(k): round(load[k], 3) for k in chosen}


def mask_status(cohort, model):
    gate = c.mask_gate(cohort, model)
    return gate["status"] if gate else None


def build_tasks():
    tasks = {}
    if not c.SELFTEST:
        for cohort in c.COHORTS:
            for model, (py, script) in MASK_SCRIPT.items():
                tid = f"mask.{model}.{cohort}"
                tasks[tid] = dict(id=tid, kind="mask", threads=1, priority=0, cohort=cohort, cost=SIZE[cohort],
                                  cmd=[py, "-B", str(c.HERE / script), cohort], done=c.mask_receipt(cohort, model).exists, deps=lambda gates: True)
    for uid, u in c.units().items():
        cost = SIZE.get(u["cohort"], 1.0) * (2.0 if u["config"] == "S" else 1.0)
        if u["role"] == "gate":
            deps, priority = (lambda gates: True), 1
        else:
            deps = lambda gates, k=u["cohort"], m=u["mask"]: gates.get(k) == "PASS" and mask_status(k, m) == "PASS"
            priority = 3
        tasks[uid] = dict(id=uid, kind="unit", threads=u["threads"], priority=priority, cohort=u["cohort"], cost=cost,
                          cmd=[c.PY, "-B", str(c.HERE / "e3_task.py"), "--unit", uid], done=c.unit_marker(u).exists, deps=deps, unit=u)
    return tasks


def gate_state():
    out = {}
    for cohort in c.COHORTS:
        p = c.RESULTS / "gate" / f"GATE_{cohort}.json"
        if p.exists():
            out[cohort] = c.read(p)["status"]
    return out


def main():
    protocol = c.read(c.BASE / "PROTOCOL.sha256.json")
    assert c.sha(c.BASE / "PROTOCOL.md") == protocol["sha256"], "Protocol changed after hashing"
    STATE.mkdir(parents=True, exist_ok=True)
    (LOGS / "tasks").mkdir(parents=True, exist_ok=True)
    with (STATE / "DRIVER.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cores, load = pick_cores()
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
        c.write_new(STATE / f"CORES_{stamp}.json", dict(utc=c.now(), cores=cores, load_when_chosen=load, driver_pid=os.getpid()))
        tasks = build_tasks()
        free = list(cores)
        active, failed, started_at = {}, {}, time.monotonic()
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                   NUMEXPR_NUM_THREADS="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1",
                   HF_HOME=str(c.E / "cache/huggingface"), MPLCONFIGDIR=str(c.E / "cache/matplotlib"),
                   NUMBA_CACHE_DIR=str(c.E / "cache/numba"), XDG_CACHE_HOME=str(c.E / "cache/xdg"), TMPDIR=str(c.E / "cache/tmp"))
        for name in ("huggingface", "matplotlib", "numba", "xdg", "tmp"):
            (c.E / "cache" / name).mkdir(parents=True, exist_ok=True)

        def state_of(t, gates):
            if t["id"] in active:
                return "running"
            if t["done"]():
                return "done"
            if t["id"] in failed:
                return "failed"
            if t["kind"] == "unit" and t["unit"]["role"] == "main" and (gates.get(t["cohort"]) == "FAIL" or mask_status(t["cohort"], t["unit"]["mask"]) == "FAIL"):
                return "blocked_gate_failed"
            return "pending"

        def status(state, **extra):
            gates = gate_state()
            counts = {}
            for t in tasks.values():
                key = t["kind"] + ("" if t["kind"] != "unit" else "." + t["unit"]["role"])
                st = state_of(t, gates)
                counts.setdefault(key, {}).setdefault(st, 0)
                counts[key][st] += 1
            masks = {f"{m}.{k}": mask_status(k, m) for k in c.COHORTS for m in c.MODELS}
            c.write_status(c.BASE / "STATUS.json", dict(updated_utc=c.now(), state=state, driver_pid=os.getpid(), cores=cores,
                gates=gates, mask_gates=masks, counts=counts,
                running=[dict(id=k, cores=v["cores"], minutes=round((time.monotonic() - v["tick"]) / 60, 1)) for k, v in active.items()],
                failed=failed, driver_wall_hours=round((time.monotonic() - started_at) / 3600, 2), protocol_sha256=protocol["sha256"], **extra))

        def launch(t):
            use = [free.pop(0) for _ in range(t["threads"])]
            log = LOGS / "tasks" / f"{t['id']}__{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f')}.log"
            stream = log.open("x")
            cmd = t["cmd"] + (["--cores", ",".join(map(str, use))] if t["kind"] == "unit" else [])
            pre = None if t["kind"] == "unit" else (lambda: os.sched_setaffinity(0, set(use)))
            proc = subprocess.Popen(cmd, stdout=stream, stderr=subprocess.STDOUT, env=env, cwd=str(c.E), preexec_fn=pre)
            active[t["id"]] = dict(proc=proc, stream=stream, log=log, cores=use, tick=time.monotonic())

        def run_gate(cohort):
            use = free.pop(0)
            log = LOGS / f"gate_{cohort}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}.log"
            with log.open("x") as f:
                rc = subprocess.run([c.PY, "-B", str(c.HERE / "e3_gate.py"), cohort], stdout=f, stderr=subprocess.STDOUT, env=env,
                                    cwd=str(c.E), preexec_fn=lambda: os.sched_setaffinity(0, {use})).returncode
            free.insert(0, use)
            if rc != 0 and not (c.RESULTS / "gate" / f"GATE_{cohort}.json").exists():
                failed[f"gate.{cohort}"] = dict(returncode=rc, log=str(log))

        while True:
            for tid, v in list(active.items()):
                rc = v["proc"].poll()
                if rc is None:
                    continue
                v["stream"].close()
                free.extend(v["cores"]); free.sort()
                del active[tid]
                if rc != 0 or not tasks[tid]["done"]():
                    failed[tid] = dict(returncode=rc, log=str(v["log"]), utc=c.now())
            gates = gate_state()
            for cohort in c.COHORTS:
                gate_units = [t for t in tasks.values() if t["kind"] == "unit" and t["unit"]["role"] == "gate" and t["cohort"] == cohort]
                if cohort not in gates and f"gate.{cohort}" not in failed and all(t["done"]() for t in gate_units) and free:
                    status("RUNNING", note=f"gate {cohort}")
                    run_gate(cohort)
                    gates = gate_state()
            pending = [t for t in tasks.values() if t["id"] not in active and t["id"] not in failed and not t["done"]()]
            runnable = sorted([t for t in pending if t["deps"](gates)], key=lambda t: (t["priority"], -t.get("cost", 0), t["id"]))
            for t in runnable:
                if t["threads"] <= len(free):
                    launch(t)
            if not active:
                pending = [t for t in tasks.values() if t["id"] not in failed and not t["done"]()]
                if not [t for t in pending if t["deps"](gate_state())]:
                    break
            status("RUNNING")
            time.sleep(10)

        status("ANALYSIS")
        outcome = {}
        for name in (("e3_analyze.py",) if c.SELFTEST else ("e3_analyze.py", "e3_finalize.py")):
            log = LOGS / f"{name[:-3]}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}.log"
            with log.open("x") as f:
                outcome[name] = subprocess.run([c.PY, "-B", str(c.HERE / name)], stdout=f, stderr=subprocess.STDOUT, env=env, cwd=str(c.E),
                                               preexec_fn=lambda: os.sched_setaffinity(0, {cores[0]})).returncode
        incomplete = [t["id"] for t in tasks.values() if not t["done"]()]
        clean = not failed and not incomplete and all(v == 0 for v in outcome.values())
        status("COMPLETE" if clean else "COMPLETE_WITH_FAILURES", post=outcome, incomplete_tasks=incomplete)


if __name__ == "__main__":
    main()
