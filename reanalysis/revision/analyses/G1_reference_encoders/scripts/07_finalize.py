"""G1 receipt: stage results, timeline, gate outcomes, per-encoder receipts and SHA-256 of every deliverable.
Reads only; writes RECEIPT_<utc>.json and RECEIPT.json. Run after README.md has been written."""
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import g1_common as g


def main():
    protocol = g.read(g.G1 / "PROTOCOL.sha256.json")
    g.need(g.sha(g.G1 / "PROTOCOL.md") == protocol["sha256"], "PROTOCOL.md changed after hashing")
    gates = sorted((g.G1 / "results/equivalence_gate").glob("*/GATE.json"))
    gate_a = g.read(gates[-1])
    encoders = {}
    for model in g.MODELS:
        job = g.G1 / "runs" / ("ref_" + model)
        marker = g.read(job / "COMPLETE.json")
        out = job / "invocations" / Path(marker["invocation"]).name
        done = g.read(out / "COMPLETE.json")
        verified = g.read(job / "VERIFIED.json")
        invocations = sorted(p.name for p in (job / "invocations").iterdir())
        encoders[model] = dict(cells=done["cells"], wall_seconds_final_invocation=done["wall_seconds"], invocations=invocations,
            failed_invocations=[p.parent.name for p in sorted((job / "invocations").glob("*/FAILED.json"))], verified=verified["status"],
            embedding_sha256=done["output_sha256"]["embedding.npy"], binding=done["binding"], batches={k: v for k, v in done["batches"].items() if k != "committed_sha256"},
            started_utc=g.read(out / "STARTED.json")["time"], finished_utc=done["time"])
    fits = g.read(g.G1 / "results/fits/COMPLETE.json")
    tables = g.read(g.G1 / "results/tables/COMPLETE.json")
    files = {}
    small = ["PROTOCOL.md", "PROTOCOL.sha256.json", "AMENDMENTS.md", "README.md", "data/MATERIALIZED.json", "data/reference/reference_receipt.json",
             "data/reference/reference_cells.csv", "data/reference/reference_counts.h5ad", "data/panels/panels_long.csv", "data/query/query_cells.csv",
             "data/query/query_counts_fullobject_daxis.npz", "data/expression/expression_gene_universe.csv", "data/gate/lung64_receipt.json", "results/SUMMARY_TABLES.md",
             "results/explore/EXPLORE.json", "results/fits/COMPLETE.json"]
    for rel in small:
        files[rel] = g.sha(g.G1 / rel)
    for folder in ("scripts", "results/tables", "results/gate_b2", "results/gate_determinism", "results/equivalence_gate"):
        for p in sorted((g.G1 / folder).rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".npz":
                files[str(p.relative_to(g.G1))] = g.sha(p)
    for p in sorted((g.G1 / "results/fits").glob("*/*")):
        files[str(p.relative_to(g.G1))] = g.sha(p)
    receipt = dict(workstream="G1_reference_encoders", generated_utc=g.now(), protocol_sha256=protocol["sha256"], protocol_recorded_utc=protocol["recorded_utc"],
        protocol_unchanged_since_hash=True,
        scripts_changed_or_added_after_hash={n: dict(at_hash=protocol["scripts_sha256"].get(n), now=g.sha(g.HERE / n)) for n in sorted(p.name for p in g.HERE.iterdir() if p.is_file())
                                             if protocol["scripts_sha256"].get(n) != g.sha(g.HERE / n)},
        inputs=g.read(g.G1 / "data/MATERIALIZED.json")["status"], inputs_unchanged_since_hash=g.sha(g.G1 / "data/MATERIALIZED.json") == protocol["inputs_materialized_sha256"],
        gate_A_embedding_equivalence=dict(passed_models=gate_a["passed_models"], attempt=gates[-1].parent.name, utc=gate_a["utc"],
                                          bitwise={m: all(r for r in [gate_a["models"][m]["status"] == "PASS"]) for m in gate_a["models"]}),
        gate_B_b2_reproduction=g.read(g.G1 / "results/gate_b2/GATE.json"),
        gate_C_determinism=g.read(g.G1 / "results/gate_determinism/GATE.json"),
        reference_encoders=encoders, fits=dict(units=fits["units"], not_converged=fits["not_converged"], main_run_equals_determinism_gate_run=fits["main_run_equals_determinism_gate_run"], utc=fits["utc"]),
        scoring=dict(utc=tables["utc"], bootstrap=tables["bootstrap"], cells=tables["cells"], donors=tables["donors"], scored_units=tables["scored_units"]),
        independent_replay=g.read(g.G1 / "results/tables/INDEPENDENT_REPLAY.json"),
        main_numbers_sha256=g.sha(g.G1 / "results/tables/MAIN_NUMBERS.tsv"), files=files)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    g.write_new(g.G1 / f"RECEIPT_{stamp}.json", receipt)
    shutil.copyfile(g.G1 / f"RECEIPT_{stamp}.json", g.G1 / "RECEIPT.json")
    print("receipt", stamp, "files", len(files))


if __name__ == "__main__":
    main()
