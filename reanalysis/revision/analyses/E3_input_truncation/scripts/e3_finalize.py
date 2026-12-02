"""Receipt of workstream E3: SHA-256 of the small deliverables. Writes RECEIPT_<utc>.json and refreshes RECEIPT.json."""
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import e3common as c


def main():
    files = {}
    for pattern in ("PROTOCOL.md", "PROTOCOL.sha256.json", "AMENDMENTS.md", "README.md", "scripts/*", "results/E2_REFERENCE.json",
                    "results/gate/*.json", "results/tables/*", "results/masks/*.json", "results/driver/CORES_*.json",
                    "results/SUMMARY_TABLES.md", "results/verify/*.json", "logs/mask_recheck*.log"):
        for p in sorted(c.E.glob(pattern)):
            if p.is_file():
                files[str(p.relative_to(c.E))] = c.sha(p)
    units = c.units()
    done = {uid: c.sha(c.unit_marker(u)) for uid, u in units.items() if c.unit_marker(u).exists()}
    gates = {p.stem: c.read(p)["status"] for p in sorted((c.RESULTS / "gate").glob("GATE_*.json"))}
    masks = {f"mask_{m}_{k}": dict(c.mask_gate(k, m) or {}, first_evaluation=c.read(c.mask_receipt(k, m))["status"] if c.mask_receipt(k, m).exists() else None)
             for k in c.COHORTS for m in c.MODELS}
    records = [c.read(p) for p in sorted(c.FITS.glob("*/*/*/fold*/*/COMPLETE.json"))]
    protocol = c.read(c.E / "PROTOCOL.sha256.json")
    receipt = dict(utc=c.now(), workstream="E3_input_truncation", post_hoc=True, protocol=protocol,
        protocol_unchanged=c.sha(c.E / "PROTOCOL.md") == protocol["sha256"], gates=gates, masks=masks,
        units_total=len(units), units_complete=len(done), fits_complete=len(records),
        fits_not_converged=sum(not r["converged"] for r in records), encoder_forward_passes=0,
        unit_markers_sha256=done, files_sha256=files, status=c.read(c.E / "STATUS.json") if (c.E / "STATUS.json").exists() else None)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    c.write_new(c.E / f"RECEIPT_{stamp}.json", receipt)
    c.write_status(c.E / "RECEIPT.json", receipt)
    print("receipt", stamp, "units", len(done), "/", len(units), "fits", len(records))


if __name__ == "__main__":
    main()
