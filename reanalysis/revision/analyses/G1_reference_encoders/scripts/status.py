"""Assemble the machine-readable STATUS.json of workstream G1 from the per-stage status files (no science)."""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import g1_common as g


def main():
    parts = {}
    for p in sorted((g.G1 / "status").glob("*.json")):
        try:
            parts[p.stem] = g.read(p)
        except Exception as e:      # a concurrent replace; the next refresh fixes it
            parts[p.stem] = {"unreadable": str(e)}

    def exists(rel):
        return (g.G1 / rel).exists()
    gates = sorted((g.G1 / "results/equivalence_gate").glob("*/GATE.json"))
    fits = sorted((g.G1 / "results/fits").glob("*/*.json"))
    stages = dict(
        protocol_hashed=exists("PROTOCOL.sha256.json"), inputs_materialized=exists("data/MATERIALIZED.json"),
        embedding_gate_evaluated=bool(gates), embedding_gate_passed_models=g.read(gates[-1])["passed_models"] if gates else [],
        b2_reproduction_gate=g.read(g.G1 / "results/gate_b2/GATE.json")["status"] if exists("results/gate_b2/GATE.json") else None,
        determinism_gate=g.read(g.G1 / "results/gate_determinism/GATE.json")["status"] if exists("results/gate_determinism/GATE.json") else None,
        reference_encoders_verified={m: exists(f"runs/ref_{m}/VERIFIED.json") for m in g.MODELS},
        fit_units_complete=len(fits), fits_complete=exists("results/fits/COMPLETE.json"), scoring_complete=exists("results/tables/COMPLETE.json"),
        receipt=exists("RECEIPT.json"))
    g.write_status(g.G1 / "STATUS.json", dict(updated_utc=g.now(), workstream="G1_reference_encoders",
        how_to_resume="README.md, section 'How to pick up'. bash scripts/launch_encoders.sh ref ; bash scripts/launch_analysis.sh . Both resume in place.",
        stages=stages, parts=parts))


if __name__ == "__main__":
    main()
