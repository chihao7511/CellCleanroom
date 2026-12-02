"""E1 receipt: file hashes of protocol, inputs manifest, gate records, tables, scripts and documents, and a
digest over every unit marker. Writes RECEIPT_<utc>.json (write-once) and refreshes RECEIPT.json (copy of the newest).
"""
import hashlib
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import e1_common as c


def hashes(paths):
    return {str(p.relative_to(c.E1)): c.sha(p) for p in sorted(paths) if p.is_file()}   # missing files are skipped


def main():
    protocol = c.read(c.E1 / "PROTOCOL.sha256.json")
    c.need(c.sha(c.E1 / "PROTOCOL.md") == protocol["sha256"], "Protocol changed after hashing")
    units = {}
    for cohort in c.COHORT_ORDER:
        base = c.FITS / cohort
        markers = sorted(base.glob("*/fold*/*.json")) if base.exists() else []
        h = hashlib.sha256()
        for m in markers:
            h.update(str(m.relative_to(c.E1)).encode())
            h.update(c.sha(m).encode())
        expected = sum(len(c.units(cohort, rep)) for rep in c.REPS) * len(c.FOLDS)
        gate = c.gate_dir(cohort) / "GATE.json"
        units[cohort] = dict(units_expected=expected, units_finished=len(markers), markers_digest=h.hexdigest(),
                             gate=c.read(gate) if gate.exists() else None)
    tables = c.E1 / "results/tables"
    docs = [c.E1 / n for n in ("PROTOCOL.md", "PROTOCOL.sha256.json", "AMENDMENTS.md", "README.md", "STATUS.json")]
    receipt = dict(utc=c.now(), workstream="E1_scale_readout", protocol=protocol, cohorts=units,
        inputs_manifest_sha256=c.sha(c.E1 / "results/INPUTS.json"),
        tables_complete=c.read(tables / "COMPLETE.json") if (tables / "COMPLETE.json").exists() else None,
        files=dict(**hashes(p for p in docs if p.exists()), **hashes(c.HERE.glob("*.py")), **hashes(c.HERE.glob("*.sh")),
                   **hashes(tables.glob("*") if tables.exists() else []), **hashes((c.E1 / "results/gate").glob("*/*")),
                   **hashes([c.E1 / "results/INPUTS.json", c.E1 / "results/SUMMARY_TABLES.md"]), **hashes((c.E1 / "results/verify").glob("*")),
                   **hashes((c.E1 / "logs").glob("0*.log"))),
        note="Unit arrays (results/fits/**/*.npz) stay on the server; every unit marker (.json) records the SHA-256 of its array.")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    c.write_new(c.E1 / f"RECEIPT_{stamp}.json", receipt)
    c.write_status(c.E1 / "RECEIPT.json", receipt)
    print("receipt", stamp)


if __name__ == "__main__":
    main()
