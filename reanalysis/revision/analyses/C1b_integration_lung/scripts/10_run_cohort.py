"""C1 driver for one cohort = one "job": confined to a fixed CPU set (sched_setaffinity); every task is additionally pinned to
its own exclusive CPU(s) of that set (weight w -> w CPUs), so worker thread pools cannot oversubscribe. CPUs occupied by build
processes of an earlier driver invocation can be reserved with --reserve pid:cpu,cpu;... and are released when the pid exits.
Idempotent (skips finished outputs). Concurrency only; no analysis setting lives here."""
import argparse, json, os, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from c1_common import C, RES, REPS, COHORTS, BASES, ENCODERS, N_RESAMPLES, all_reps

PY = str(C.parent / "envs/C1/bin/python")
PY_SCVI = str(C.parent / "envs/C1_scvi/bin/python")
CAP = 16
HEAVY_CAP = 3


def env(threads):
    e = dict(os.environ)
    for k in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"]:
        e[k] = str(threads)
    e["XLA_FLAGS"] = f"--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads={threads}"
    e["JAX_PLATFORMS"] = "cpu"; e["CUDA_VISIBLE_DEVICES"] = ""; e["PYTHONDONTWRITEBYTECODE"] = "1"
    e["PYTHONPATH"] = str(HERE); e["MPLCONFIGDIR"] = str(C / "cache/mpl"); e["NUMBA_CACHE_DIR"] = str(C / "cache/numba")
    return e


def build_tasks(cohort, stages, resamples):
    cfg = COHORTS[cohort]; reps = all_reps(cohort); T = []
    rd = REPS / cohort
    if "build" in stages:
        T.append(dict(name="pca", cmd=[PY, str(HERE / "03_build_pca.py"), cohort], w=1, out=rd / "expression_pca.json", after=[]))  # C1: w=CAP; C1b compute rule: one CPU, one thread
        for bk in cfg["batch_keys"]:
            T.append(dict(name=f"scvi__{bk}", cmd=[PY_SCVI, str(HERE / "05_scvi.py"), cohort, bk, "3"], w=3,
                          out=rd / f"expression_scvi__{bk}.json", after=["pca"]))
        for bk in cfg["batch_keys"]:
            for b in ["uce_33l", "uce_4l", "scgpt_cp", "geneformer_v1", "expression_pca"]:
                T.append(dict(name=f"harmony__{b}__{bk}", cmd=[PY, str(HERE / "04_harmony.py"), cohort, b, bk], w=1,
                              out=rd / f"{b}__harmony__{bk}.json", after=["pca"]))
        T.append(dict(name="validate_E2", cmd=[PY, str(HERE / "06_validate_E2.py"), cohort], w=1,
                      out=RES / "validation" / f"E2_silhouette_kernel_validation_{cohort}.json", after=["pca"]))

    def dep(rep_id):
        i = reps[rep_id]
        if i["correction"] == "none":
            return ["pca"]
        if i["correction"] == "harmony":
            return ["pca", f"harmony__{i['base']}__{i['fit_batch_key']}"]
        return ["pca", f"scvi__{i['fit_batch_key']}"]

    def order(rep_id):  # high-dimensional (slow) representations first
        return 0 if "uce" in rep_id else (1 if "scgpt" in rep_id else 2)

    if "full" in stages:
        for rep_id in sorted(reps, key=order):
            for lk in cfg["label_keys"]:
                heavy = (lk == cfg["label_keys"][0]) and order(rep_id) < 2
                T.append(dict(name=f"full__{rep_id}__{lk}", w=1, heavy=heavy, after=dep(rep_id),
                              cmd=[PY, str(HERE / "07_metrics_unit.py"), "--cohort", cohort, "--rep", rep_id, "--label-key", lk],
                              out=RES / "units" / cohort / "full" / f"{rep_id}__{lk}.json"))
    if "resample" in stages:
        pbk, plk = cfg["batch_keys"][0], cfg["label_keys"][0]
        rs_reps = [r for r, i in reps.items() if i["fit_batch_key"] in (None, pbk)]
        for r in resamples:
            for rep_id in sorted(rs_reps, key=order):
                T.append(dict(name=f"rs{r:02d}__{rep_id}", w=1, after=dep(rep_id),
                              cmd=[PY, str(HERE / "07_metrics_unit.py"), "--cohort", cohort, "--rep", rep_id, "--label-key", plk, "--resample", str(r)],
                              out=RES / "units" / cohort / f"rs{r:02d}" / f"{rep_id}__{plk}.json"))
    return T


def dep_outputs(cohort):
    """Outputs of build tasks, so that a driver started without the build stage can wait for a build still running elsewhere."""
    rd = REPS / cohort; d = {"pca": rd / "expression_pca.json"}
    for bk in COHORTS[cohort]["batch_keys"]:
        d[f"scvi__{bk}"] = rd / f"expression_scvi__{bk}.json"
        for b in BASES:
            d[f"harmony__{b}__{bk}"] = rd / f"{b}__harmony__{bk}.json"
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", required=True); ap.add_argument("--cpus", required=True, help="e.g. 96-107")
    ap.add_argument("--reserve", default="", help="pid:cpu,cpu;pid:cpu  CPUs of the set held by already-running build processes")
    ap.add_argument("--heavy-cap", type=int, default=HEAVY_CAP)
    ap.add_argument("--skip", default="", help="comma-separated task names that are in flight under another driver invocation (never launched here)")
    ap.add_argument("--stages", default="build,full,resample"); ap.add_argument("--resamples", default=f"1-{N_RESAMPLES}")
    a = ap.parse_args()
    lo, hi = map(int, a.cpus.split("-")); cpus = set(range(lo, hi + 1)); cap = len(cpus); assert 1 <= cap <= CAP
    os.sched_setaffinity(0, cpus)
    reserved = {}
    for item in filter(None, a.reserve.split(";")):
        pid, cs = item.split(":"); reserved[int(pid)] = [int(c) for c in cs.split(",")]
        assert set(reserved[int(pid)]) <= cpus
    free = sorted(cpus - {c for cs in reserved.values() for c in cs})
    rlo, rhi = map(int, a.resamples.split("-"))
    tasks = build_tasks(a.cohort, a.stages.split(","), range(rlo, rhi + 1))
    logd = C / "logs" / "tasks" / a.cohort; logd.mkdir(parents=True, exist_ok=True)
    (C / "cache/mpl").mkdir(parents=True, exist_ok=True); (C / "cache/numba").mkdir(parents=True, exist_ok=True)
    journal = (C / "logs" / f"task_journal_{a.cohort}.jsonl").open("a")

    def log(**kw):
        kw["utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()); journal.write(json.dumps(kw) + "\n"); journal.flush()
        print(json.dumps(kw), flush=True)

    log(event="driver_start", cohort=a.cohort, cpus=sorted(cpus), reserved={str(k): v for k, v in reserved.items()}, n_tasks=len(tasks),
        stages=a.stages, resamples=a.resamples, pid=os.getpid(), pinning="one exclusive CPU per unit of task weight")
    skip = set(filter(None, a.skip.split(",")))
    tasks = [t for t in tasks if t["name"] not in skip]
    log(event="tasks_left_to_other_invocation", n=len(skip), tasks=sorted(skip))
    state = {t["name"]: ("done" if t["out"].exists() else "pending") for t in tasks}
    known = set(state); ext = dep_outputs(a.cohort); t_begin = time.time()
    running = {}
    while True:
        for pid in list(reserved):
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                free.extend(reserved.pop(pid)); free.sort(); log(event="reserved_cpus_released", pid=pid, free=len(free))
        for name, (p, t0, t) in list(running.items()):
            rc = p.poll()
            if rc is not None:
                ok = rc == 0 and t["out"].exists()
                state[name] = "done" if ok else "failed"
                log(event="task_end", task=name, returncode=rc, ok=ok, seconds=round(time.time() - t0, 1))
                free.extend(t["cpus"]); free.sort()
                del running[name]
        heavy = sum(1 for _, _, t in running.values() if t.get("heavy"))
        for t in tasks:
            if state[t["name"]] != "pending":
                continue
            deps = [d for d in t["after"] if d in known]
            if any(state[d] == "failed" or state[d] == "skipped" for d in deps):
                state[t["name"]] = "skipped"; log(event="task_skipped_dependency_failed", task=t["name"]); continue
            # a dependency not scheduled in this invocation must already exist on disk (checked through its output by the task itself)
            if any(state[d] != "done" for d in deps):
                continue
            missing = [d for d in t["after"] if d not in known and not ext[d].exists()]
            if missing:  # built by another driver invocation on the same pinned CPU set; wait (bounded)
                if time.time() - t_begin > 8 * 3600:
                    state[t["name"]] = "skipped"; log(event="task_skipped_external_dependency_timeout", task=t["name"], missing=missing)
                continue
            w = min(t["w"], cap)
            if w > len(free) or (t.get("heavy") and heavy >= a.heavy_cap):
                continue
            mine = [free.pop(0) for _ in range(w)]; t["cpus"] = mine
            f = (logd / f"{t['name']}.log").open("a")
            p = subprocess.Popen(t["cmd"], stdout=f, stderr=subprocess.STDOUT, env=env(w), cwd=str(HERE),
                                 preexec_fn=lambda c=tuple(mine): os.sched_setaffinity(0, set(c)))
            running[t["name"]] = (p, time.time(), t); state[t["name"]] = "running"
            heavy += 1 if t.get("heavy") else 0
            log(event="task_start", task=t["name"], weight=w, cpus=mine, heavy=bool(t.get("heavy")))
        if not running and not any(v == "pending" for v in state.values()):
            break
        time.sleep(5)
    summary = {s: sum(1 for v in state.values() if v == s) for s in ["done", "failed", "skipped"]}
    log(event="driver_end", cohort=a.cohort, **summary, failed=[k for k, v in state.items() if v == "failed"])


if __name__ == "__main__":
    main()
