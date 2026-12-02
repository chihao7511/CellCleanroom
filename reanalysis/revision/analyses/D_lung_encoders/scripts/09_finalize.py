"""Collect run receipts, main numbers and a file inventory into RECEIPT.json (no science).
Usage: 09_finalize.py   (run with the venv-geneformer interpreter; safe to rerun: writes RECEIPT_<utc>.json
and replaces the pointer file RECEIPT.json only through a new dated record)."""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c

MODEL_METHOD = {"geneformer_v1": "geneformer (+ geneformer_secondary)", "scgpt_cp": "scgpt", "uce_4l": "uce4", "uce_33l": "uce33"}


def encoder_records():
    result = {}
    for mode in ("gate", "lung"):
        for model in c.MODELS:
            job = c.D / "runs" / f"{mode}_{model}"
            if not job.exists():
                continue
            exits = [c.read(p) for p in sorted(job.glob("EXIT_*.json"))]
            failed = sorted(str(p.relative_to(c.D)) for p in job.glob("invocations/*/FAILED.json"))
            record = dict(invocations=[e["invocation"] for e in exits], exit_codes=[e["returncode"] for e in exits],
                          failure_records=failed, verified=(job / "VERIFIED.json").exists())
            if (job / "COMPLETE.json").exists():
                marker = c.read(job / "COMPLETE.json")
                out = job / "invocations" / Path(marker["invocation"]).name
                done = c.read(out / "COMPLETE.json")
                receipt = c.read(job / ("RECEIPT_" + out.name + ".json"))
                record.update(cells=done["cells"], wall_seconds_final_invocation=done["wall_seconds"],
                    driver_wall_seconds_all_invocations=sum(e["driver_wall_seconds"] for e in exits),
                    batches={k: v for k, v in done["batches"].items() if k != "committed_sha256"},
                    inputs=receipt["inputs"], outputs_sha256=receipt["outputs_sha256"], binding=done["binding"],
                    completion_sha256=marker["completion_sha256"],
                    verified_sha256=c.sha(job / "VERIFIED.json") if (job / "VERIFIED.json").exists() else None)
                work = out / "work"
                for name in ("tokenization_receipt.json", "mapping_receipt.json"):
                    if (work / name).exists():
                        r = c.read(work / name)
                        record[name] = {k: v for k, v in r.items() if k not in ("retained_source_feature_ids", "token_files_sha256", "parameters")}
            result[f"{mode}_{model}"] = record
    return result


def main_numbers():
    tables = c.D / "results/tables"
    if not (tables / "COMPLETE.json").exists():
        return None
    wide = pd.read_csv(tables / "annotation_summary_wide.tsv", sep="\t")
    sel = wide[(wide.stratum == "all") & (wide.scope == "all") & (wide.split == "donor") & wide.kind.isin(["endpoint", "method_minus_expression"])]
    cols = ["kind", "method", "level", "role", "pooled_accuracy", "equal_donor_macro_recall", "low", "high", "query_cells",
            "evaluated_cells", "informative_donors", "any_nonconverged_fit"]
    out = sel[cols].copy()
    out.to_csv(tables / "MAIN_NUMBERS_donor_heldout_all_query.tsv", sep="\t", index=False, na_rep="NA")
    return json.loads(out.to_json(orient="records"))


def main():
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    numbers = main_numbers()
    small = []
    for pattern in ("PROTOCOL.md", "PROTOCOL.sha256.json", "AMENDMENTS.md", "README.md", "scripts/*", "data/lung/*.json", "data/lung/*.csv",
                    "data/lung/*.txt", "data/lung/*.h5ad", "data/gate/*", "results/count_evidence/*", "results/selection/*",
                    "results/equivalence_gate/*/*", "results/equivalence_gate/RESUME_TEST.json", "results/selftest_skin/*.json", "results/coverage/*", "results/provenance/*",
                    "results/probes/CONFIG.json", "results/probes/COMPLETE.json", "results/tables/*", "runs/*/VERIFIED.json",
                    "runs/*/RECEIPT_*.json", "runs/*/EXIT_*.json"):
        small += sorted(p for p in c.D.glob(pattern) if p.is_file())
    def exists(rel):
        return (c.D / rel).exists()
    record = dict(utc=c.now(), workstream="D_lung_encoders", protocol=c.read(c.D / "PROTOCOL.sha256.json"),
        amendments_file_present=exists("AMENDMENTS.md"),
        stages=dict(count_evidence=c.read(c.D / "results/count_evidence/COUNT_EVIDENCE.json")["gate"],
            selection={k: v for k, v in c.read(c.D / "data/lung/SELECTION.json").items() if k not in ("donors", "files")},
            materialized=c.read(c.D / "data/lung/MATERIALIZED.json")["status"],
            equivalence_gate={p.parent.name: {m: v["status"] for m, v in c.read(p)["models"].items()}
                              for p in sorted((c.D / "results/equivalence_gate").glob("*/GATE.json"))},
            selftests={p.name: c.read(p)["status"] for p in sorted((c.D / "results/selftest_skin").glob("*SELFTEST.json"))},
            probes=c.read(c.D / "results/probes/COMPLETE.json")["status"] if exists("results/probes/COMPLETE.json") else "INCOMPLETE",
            scoring={k: v for k, v in c.read(c.D / "results/tables/COMPLETE.json").items() if k not in ("outputs", "kernel_pins")}
                    if exists("results/tables/COMPLETE.json") else "INCOMPLETE"),
        encoders=encoder_records(), main_numbers_donor_heldout_all_query=numbers,
        files_sha256={str(p.relative_to(c.D)): c.sha(p) for p in small})
    c.write_new(c.D / f"RECEIPT_{stamp}.json", record)
    c.write_status(c.D / "RECEIPT.json", dict(latest=f"RECEIPT_{stamp}.json", sha256=c.sha(c.D / f"RECEIPT_{stamp}.json"), **record))
    print(json.dumps({k: record[k] for k in ("utc", "stages")}, indent=1)[:6000])
    if numbers:
        print(pd.DataFrame(numbers).to_string())


if __name__ == "__main__":
    main()
