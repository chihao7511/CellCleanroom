"""E1b receipt: hashes of protocol, gate records, tables, verification, scripts and documents; digest over all unit
markers. Writes RECEIPT_<utc>.json (write-once) and refreshes RECEIPT.json."""
import hashlib
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import e1b_common as b


def hashes(paths):
    return {str(p.relative_to(b.B)): b.sha(p) for p in sorted(paths) if p.is_file()}   # missing files are skipped


def main():
    protocol = b.read(b.B / "PROTOCOL.sha256.json")
    b.need(b.sha(b.B / "PROTOCOL.md") == protocol["sha256"], "Protocol changed after hashing")
    units = {}
    for cohort in b.COHORT_ORDER:
        base = b.FITS / cohort
        markers = sorted(base.glob("*/fold*/*.json")) if base.exists() else []
        h = hashlib.sha256()
        for m in markers:
            h.update(str(m.relative_to(b.B)).encode())
            h.update(b.sha(m).encode())
        gate = b.gate_dir(cohort) / "GATE.json"
        units[cohort] = dict(units_expected=len(b.units(cohort)) * len(b.FOLDS), units_finished=len(markers),
                             markers_digest=h.hexdigest(), gate=b.read(gate) if gate.exists() else None)
    tables = b.B / "results/tables"
    docs = [b.B / n for n in ("PROTOCOL.md", "PROTOCOL.sha256.json", "AMENDMENTS.md", "README.md", "STATUS.json")]
    receipt = dict(utc=b.now(), workstream="E1b_expression_r5000ps", post_hoc=True, protocol=protocol, cohorts=units,
        e1_pins=b.E1_PINS, e1_inputs_manifest_sha256=b.E1_INPUTS_SHA256,
        tables_complete=b.read(tables / "COMPLETE.json") if (tables / "COMPLETE.json").exists() else None,
        files=dict(**hashes(p for p in docs if p.exists()), **hashes(b.HERE.glob("*.py")), **hashes(b.HERE.glob("*.sh")),
                   **hashes(tables.glob("*") if tables.exists() else []), **hashes((b.B / "results/gate").glob("*/*")),
                   **hashes((b.B / "results/verify").glob("*")), **hashes([b.B / "results/SUMMARY_TABLES.md"]),
                   **hashes((b.B / "logs").glob("0*.log"))),
        note="Unit arrays (results/fits/**/*.npz) stay on the server; every unit marker records the SHA-256 of its array.")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    b.write_new(b.B / f"RECEIPT_{stamp}.json", receipt)
    b.write_status(b.B / "RECEIPT.json", receipt)
    print("receipt", stamp)


if __name__ == "__main__":
    main()
