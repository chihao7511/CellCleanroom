"""E1b detached, resumable driver (no science here).

Phases: full-size fits of the new arm (gate phase) -> comparison with E2 per cohort -> grid for cohorts that
passed -> independent replay check -> scoring -> receipt. At most 10 CPUs (160-169), one single-threaded worker
per CPU. Finished units are never refitted; a failed worker is recorded and not retried automatically.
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
import e1b_common as b

POLL = 20
COST = {"blood": 10, "skin": 6, "lung": 3}
ENV = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
STARTED = b.now()


def phase_done(task, phase):
    cohort, fold = task
    return all(b.unit_paths(cohort, fold, u["id"])[1].exists() for u in b.units(cohort) if u["phase"] == phase)


def gate_status(cohort):
    path = b.gate_dir(cohort) / "GATE.json"
    return b.read(path)["status"] if path.exists() else "PENDING"


def counts():
    out = {}
    for cohort in b.COHORT_ORDER:
        base = b.FITS / cohort
        out[cohort] = dict(units_total=len(b.units(cohort)) * len(b.FOLDS),
                           units_done=len(list(base.glob("*/fold*/*.json"))) if base.exists() else 0, gate=gate_status(cohort))
    return out


def status(state, **extra):
    b.write_status(b.B / "STATUS.json", dict(updated_utc=b.now(), driver_started_utc=STARTED, driver_pid=os.getpid(), state=state,
        cpus=list(b.CPUS), loadavg=list(os.getloadavg()), cohorts=counts(), **extra))


def launch(args, cpu, name):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
    log = b.B / "logs/tasks" / f"{name}__{stamp}.log"
    stream = log.open("x")
    proc = subprocess.Popen([b.PY, "-B", *args], stdout=stream, stderr=subprocess.STDOUT, env=ENV, cwd=str(b.B),
                            preexec_fn=lambda: os.sched_setaffinity(0, {cpu}))
    return dict(proc=proc, stream=stream, log=log, cpu=cpu, tick=time.monotonic(), name=name)


def run_pool(phase, pending, state):
    free, active, failed = list(b.CPUS), {}, []
    total, pending = len(pending), list(pending)
    while pending or active:
        for task, job in list(active.items()):
            rc = job["proc"].poll()
            if rc is None:
                continue
            job["stream"].close()
            free.append(job["cpu"])
            free.sort()
            del active[task]
            b.write_new(job["log"].with_suffix(".exit.json"), dict(task=list(task), phase=phase, returncode=rc, finished_utc=b.now(),
                wall_seconds=time.monotonic() - job["tick"], cpu=job["cpu"]))
            if rc != 0 or not phase_done(task, phase):
                failed.append(list(task))
        while pending and free:
            task, cpu = pending.pop(0), free.pop(0)
            active[task] = launch([str(b.HERE / "e1b_task.py"), task[0], str(task[1]), phase, str(cpu)], cpu, f"{phase}__{task[0]}__fold{task[1]}")
        status(state, phase=phase, tasks_total=total, tasks_pending=len(pending), tasks_failed=failed,
               active=[dict(task=list(t), cpu=j["cpu"], minutes=round((time.monotonic() - j["tick"]) / 60, 1)) for t, j in active.items()])
        if pending or active:
            time.sleep(POLL)
    return failed


def run_one(args, name, state):
    job = launch(args, b.CPUS[0], name)
    while job["proc"].poll() is None:
        status(state, step=name)
        time.sleep(5)
    job["stream"].close()
    return job["proc"].returncode, job["log"]


def main():
    protocol = b.read(b.B / "PROTOCOL.sha256.json")
    assert b.sha(b.B / "PROTOCOL.md") == protocol["sha256"], "Protocol changed after hashing"
    (b.B / "logs/tasks").mkdir(parents=True, exist_ok=True)
    b.FITS.mkdir(parents=True, exist_ok=True)
    with (b.B / "results/DRIVER.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        failures = {}
        order = sorted(b.tasks(), key=lambda t: -COST[t[0]])
        failures["gate_fits"] = run_pool("gate", [t for t in order if not phase_done(t, "gate") and gate_status(t[0]) == "PENDING"], "GATE_FITS")
        for cohort in b.COHORT_ORDER:
            if gate_status(cohort) == "PENDING" and all(phase_done(t, "gate") for t in b.tasks() if t[0] == cohort):
                rc, _ = run_one([str(b.HERE / "e1b_gate.py"), cohort], f"gatecompare__{cohort}", "GATE_COMPARE")
                if rc != 0:
                    failures.setdefault("gate_compare", []).append(cohort)
        passed = [cohort for cohort in b.COHORT_ORDER if gate_status(cohort) == "PASS"]
        failures["grid"] = run_pool("grid", [t for t in order if t[0] in passed and not phase_done(t, "grid")], "GRID")
        complete = bool(passed) and all(phase_done(t, "grid") for t in b.tasks() if t[0] in passed)
        if not complete or any(failures.values()):
            status("STOPPED_INCOMPLETE", failures=failures, passed_gate=passed,
                   note="see logs/tasks/*.exit.json; relaunching the driver resumes without refitting finished units")
            sys.exit(2)
        if not list((b.B / "results/verify").glob("REPLAY_CHECK_*.json")) if (b.B / "results/verify").exists() else True:
            rc, log = run_one([str(b.HERE / "e1b_replay_check.py")], "replay_check", "REPLAY_CHECK")
            if rc != 0:
                status("REPLAY_CHECK_FAILED", failures=failures, passed_gate=passed, note=str(log))
                sys.exit(4)
        target = b.B / "results/tables"
        if not (target / "COMPLETE.json").exists():
            if target.exists():
                os.rename(target, b.B / ("results/tables.failed-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")))
            rc, log = run_one([str(b.HERE / "e1b_score.py"), str(target)], "score", "SCORING")
            if rc != 0:
                status("SCORING_FAILED", failures=failures, passed_gate=passed, note=str(log))
                sys.exit(3)
        rc, _ = run_one([str(b.HERE / "e1b_finalize.py")], "finalize", "FINALIZING")
        status("COMPLETE" if rc == 0 else "FINALIZE_FAILED", failures=failures, passed_gate=passed,
               not_passed_gate=[x for x in b.COHORT_ORDER if x not in passed])


if __name__ == "__main__":
    main()
