"""Assemble the machine-readable STATUS.json from the per-stage status files (no science)."""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c


def main():
    parts = {}
    for p in sorted((c.D / "status").glob("*.json")):
        try:
            parts[p.stem] = c.read(p)
        except Exception as e:  # a concurrent replace; next refresh fixes it
            parts[p.stem] = {"unreadable": str(e)}
    def exists(rel):
        return (c.D / rel).exists()
    gates = sorted((c.D / "results/equivalence_gate").glob("*/GATE.json"))
    stages = dict(
        protocol_hashed=exists("PROTOCOL.sha256.json"), count_evidence=exists("results/count_evidence/COUNT_EVIDENCE.json"),
        selection=exists("data/lung/SELECTION.json"), counts_materialized=exists("data/lung/MATERIALIZED.json"),
        gate_evaluated=bool(gates), gate_passed_models=c.read(gates[-1])["passed_models"] if gates else [],
        lung_encoders_verified={m: exists(f"runs/lung_{m}/VERIFIED.json") for m in c.MODELS},
        probes_complete=exists("results/probes/COMPLETE.json"), scoring_complete=exists("results/tables/COMPLETE.json"))
    c.write_status(c.D / "STATUS.json", dict(updated_utc=c.now(), workstream="D_lung_encoders",
        how_to_resume="See README.md; rerun scripts/launch_encoders.sh lung and scripts/launch_probes.sh; both resume in place.",
        stages=stages, parts=parts))


if __name__ == "__main__":
    main()
