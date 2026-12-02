"""C1b step 09 (copy of C1 step 09; protocol-file layout and names adapted): RECEIPT.json — inputs with sha256, versions, runtimes, failures, output hashes. Bookkeeping only."""
import importlib.metadata, json, platform, subprocess, sys, time
from pathlib import Path
import pandas as pd
from c1_common import C, R, RES, REPS, COHORTS, SEED, RESAMPLE_SEED_BASE, N_RESAMPLES, HARMONY, PREFIX, proof, sha, all_reps, resample_donors


def main():
    rec = dict(workstream="C1b: C1 zero-shot batch-integration evaluation (scIB suite) applied to the lung cohort of workstream D", manuscript="ADVS-26-20257", reviewer_comment="R2.2",
               generated_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), root=str(C))
    frozen = (C / "PROTOCOL.sha256").read_text().split()[0]
    rec["protocol"] = dict(frozen_sha256=frozen, current_sha256=sha(C / "PROTOCOL.md"), protocol_unchanged_since_hash=(frozen == sha(C / "PROTOCOL.md")),
                           hash_record=(C / "PROTOCOL.sha256").read_text().splitlines(),
                           amendments_sha256=(sha(C / "AMENDMENTS.md") if (C / "AMENDMENTS.md").exists() else None),
                           template_protocol_C1_sha256=sha(R / "revision/C1_integration/PROTOCOL.md"))
    rec["inputs"] = {}
    for cohort in COHORTS:
        p = proof(cohort)
        rec["inputs"][cohort] = dict(counts=p["counts"], skin_master_choice=p.get("skin_master_choice"),
                                     embeddings={m: {k: v[k] for k in ["embedding", "embedding_sha256", "shape", "cell_ids_txt_sha256",
                                                                       "ordered_cell_ids_sha256", "encoder_input_sha256", "verified_status"]}
                                                 for m, v in p["embeddings"].items()},
                                     frozen_obs=p["frozen_obs"], alignment_proof_sha256=sha(RES / "alignment" / f"ALIGNMENT_PROOF_{cohort}.json"),
                                     alignment_status=p["status"])
    rec["seeds"] = dict(pca_harmony_scvi=SEED, leiden=42, kmeans_scib_default=0, resample_rng="numpy.random.default_rng(%d + r), r=1..%d" % (RESAMPLE_SEED_BASE, N_RESAMPLES),
                        e2_validation_subset_rng=0, kbet_diffusion_pynndescent_random_state=0)
    rec["harmony_options"] = HARMONY
    rec["resample_donors_left_out"] = {c: {f"rs{r:02d}": resample_donors(c, r)[1] for r in range(1, N_RESAMPLES + 1)} for c in COHORTS}
    rec["versions"] = dict(python=sys.version, platform=platform.platform(),
                           metrics_env={p: importlib.metadata.version(p) for p in ["scib-metrics", "harmonypy", "scanpy", "anndata", "numpy", "scipy", "scikit-learn", "pandas", "jax", "jaxlib", "igraph", "leidenalg", "pynndescent", "umap-learn", "h5py", "numba"]},
                           metrics_env_freeze_sha256=sha(RES / "env_C1_pip_freeze.txt"), scvi_env_freeze_sha256=sha(RES / "env_C1_scvi_pip_freeze.txt"))
    scvi_recs = [json.loads(p.read_text()) for c in COHORTS for p in sorted((REPS / c).glob("expression_scvi__*.json"))]
    if scvi_recs:
        rec["versions"]["scvi_env"] = dict(scvi_tools=scvi_recs[0]["scvi_tools"], torch=scvi_recs[0]["torch"])
    rec["representations"] = {}
    for c in COHORTS:
        d = {}
        for p in sorted((REPS / c).glob("*.json")):
            j = json.loads(p.read_text()); j.pop("history", None); j.pop("objective_harmony", None)
            d[p.stem] = j
        rec["representations"][c] = d
    journal, driver = [], []
    for c in COHORTS:
        f = C / "logs" / f"task_journal_{c}.jsonl"
        if f.exists():
            for line in f.read_text().splitlines():
                j = json.loads(line); j["cohort"] = c
                (journal if j["event"] == "task_end" else driver).append(j)
    jd = pd.DataFrame(journal)
    if len(jd):
        jd["kind"] = jd.task.str.extract(r"^(pca|scvi|harmony|validate_E2|full|rs)")[0].replace({"rs": "resample_unit", "full": "full_unit"})
        rec["runtimes"] = dict(task_seconds_by_cohort_and_kind=jd.groupby(["cohort", "kind"]).seconds.agg(["count", "sum", "median", "max"]).round(1).reset_index().to_dict("records"),
                               driver_events=[d for d in driver if d["event"] in ("driver_start", "driver_end")],
                               failed_tasks=jd[~jd.ok][["cohort", "task", "returncode", "seconds", "utc"]].to_dict("records"))
    fail = RES / "tables" / f"{PREFIX}_metric_failures.tsv"
    rec["metric_failures"] = pd.read_csv(fail, sep="\t").to_dict("records") if fail.exists() and fail.stat().st_size > 0 else []
    expected = {}
    for c, cfg in COHORTS.items():
        reps = all_reps(c)
        full = [(r, lk) for r in reps for lk in cfg["label_keys"]]
        rs = [(k, r) for k in range(1, N_RESAMPLES + 1) for r, i in reps.items() if i["fit_batch_key"] in (None, cfg["batch_keys"][0])]
        have_full = sum((RES / "units" / c / "full" / f"{r}__{lk}.json").exists() for r, lk in full)
        have_rs = sum((RES / "units" / c / f"rs{k:02d}" / f"{r}__{cfg['label_keys'][0]}.json").exists() for k, r in rs)
        expected[c] = dict(full_units_expected=len(full), full_units_present=have_full, resample_units_expected=len(rs), resample_units_present=have_rs)
    rec["unit_completeness"] = expected
    rec["scripts_sha256"] = {p.name: sha(p) for p in sorted((C / "scripts").glob("*.py")) + sorted((C / "scripts").glob("*.sh"))}
    c1s = R / "revision/C1_integration/scripts"
    rec["scripts_vs_C1_template"] = {p.name: ("byte-identical to C1" if (c1s / p.name).exists() and sha(c1s / p.name) == sha(p) else
                                              ("adapted copy of C1" if (c1s / p.name).exists() else "new in C1b"))
                                     for p in sorted((C / "scripts").glob("*.py")) + sorted((C / "scripts").glob("*.sh"))}
    nest = RES / "alignment" / "BATCH_KEY_NESTING_lung.json"
    rec["batch_key_nesting_and_confounding"] = json.loads(nest.read_text()) if nest.exists() else None
    rec["outputs_sha256"] = {str(p.relative_to(C)): sha(p) for p in sorted((RES / "tables").glob("*.tsv")) + sorted((RES / "tables").glob("*.txt")) + sorted((RES / "validation").glob("*.json")) + sorted((RES / "alignment").glob("*.json"))}
    rec["dropped_or_deviations"] = json.loads((C / "DEVIATIONS.json").read_text()) if (C / "DEVIATIONS.json").exists() else []
    (C / "RECEIPT.json").write_text(json.dumps(rec, indent=2, default=str) + "\n")
    print("RECEIPT_WRITTEN", json.dumps(expected))


if __name__ == "__main__":
    main()
