"""E1 input manifest: SHA-256 of every input file and of the stored full-size fits that the gate must reproduce.

Hashing and metadata only: no feature is computed, no classifier is fitted, no stored prediction is scored.
Writes results/INPUTS.json once.
"""
import os
import sys
os.sched_setaffinity(0, {160})
sys.dont_write_bytecode = True
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e1_common as c


def main():
    k_sha = c.sha(c.D_SCRIPTS / "probe_kernels.py")
    out = dict(utc=c.now(), d_probe_kernels_sha256=k_sha, python=c.PY, cohorts_order=list(c.COHORT_ORDER))
    import importlib.util
    spec = importlib.util.spec_from_file_location("probe_kernels_readonly", c.D_SCRIPTS / "probe_kernels.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    out["kernel_pins"] = module.PINS
    for relative, digest in module.PINS.items():
        c.need(c.sha(c.REV / relative) == digest, "Pinned kernel source differs: " + relative)
    out["probe_versions"] = module.validate_environment()
    for cohort in c.COHORT_ORDER:
        cfg = c.COHORTS[cohort]
        a = c.load_assignments(cohort, check=False)
        entry = dict(label=cfg["label"], cells=len(a), donors=int(a.donor_id.nunique()), labels=int(a[cfg["label"]].astype(str).nunique()),
                     donors_per_fold={str(f): int(a.loc[a.donor_fold == f, "donor_id"].nunique()) for f in c.FOLDS},
                     assignments=str(cfg["assignments"]), assignments_sha256=c.sha(cfg["assignments"]),
                     counts=str(cfg["counts"]), counts_sha256=c.sha(cfg["counts"]),
                     weights=str(cfg["weights"][0]), weights_sha256=c.sha(cfg["weights"][0]),
                     stored_summary=str(cfg["stored_summary"]), stored_summary_sha256=c.sha(cfg["stored_summary"]),
                     ordered_cell_ids_sha256=c.ordered_digest(a.cell_id), embeddings={}, stored_fits={})
        for rep in c.REPS:
            if rep != "expression":
                path = c.embedding_path(cohort, rep)
                job = Path(cfg["jobs"][c.MODEL_OF[rep][0]])
                verified = c.read(job / "VERIFIED.json")
                digest = c.sha(path)
                c.need(verified["status"] == "PASS_INDEPENDENT_OUTPUT_AND_BATCH_INTEGRITY" and verified["embedding_sha256"] == digest
                       and verified["input_sha256"] == entry["counts_sha256"] and verified["cells"] == len(a),
                       "Embedding is not bound to the verified job / counts: " + cohort + " " + rep)
                c.need((path.parent / "embedding_cell_ids.txt").read_text().splitlines() == a.cell_id.tolist(), "Embedding order")
                entry["embeddings"][rep] = dict(path=str(path), sha256=digest, verified_json_sha256=c.sha(job / "VERIFIED.json"))
            entry["stored_fits"][rep] = {}
            for fold in c.FOLDS:
                folder = cfg["stored_fit"](rep, fold)
                complete = c.read(folder / "COMPLETE.json")
                name = cfg["stored_predictions"]
                digest = c.sha(folder / name)
                c.need(complete["outputs"][name] == digest, "Stored prediction file differs from its own receipt")
                entry["stored_fits"][rep][str(fold)] = dict(folder=str(folder), predictions_sha256=digest,
                    complete_sha256=c.sha(folder / "COMPLETE.json"), parameters_sha256=c.sha(folder / "parameters.npz"),
                    iterations=int(complete["iterations"]), converged=bool(complete["converged"]), train_cells=int(complete["train_cells"]))
        out[cohort] = entry
        print(cohort, "ok", flush=True)
    (c.E1 / "results").mkdir(exist_ok=True)
    c.write_new(c.E1 / "results/INPUTS.json", out)
    print(c.sha(c.E1 / "results/INPUTS.json"))


if __name__ == "__main__":
    main()
