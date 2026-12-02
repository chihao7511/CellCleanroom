"""Receipt of workstream E2: SHA-256 of the small deliverables. Writes RECEIPT_<utc>.json and refreshes RECEIPT.json."""
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import e2common as c


def main():
    files = {}
    for pattern in ("PROTOCOL.md", "PROTOCOL.sha256.json", "AMENDMENTS.md", "README.md", "scripts/*.py", "scripts/*.sh",
                    "results/gate/*.json", "results/tables/*", "results/coverage/*.json", "results/coverage/*.tsv",
                    "results/coverage/*.tsv.gz", "results/coverage/*.npz", "results/driver/CORES_*.json",
                    "logs/00*_synthetic.log", "results/summary_*.md", "results/verification/*.json", "logs/supplement_coverage*.log",
                    "logs/verify_replay.log"):
        for p in sorted(c.E.glob(pattern)):
            if p.is_file():
                files[str(p.relative_to(c.E))] = c.sha(p)
    units = c.units()
    done = {uid: c.sha(c.unit_marker(u)) for uid, u in units.items() if c.unit_marker(u).exists()}
    gates = {p.stem: c.read(p)["status"] for p in sorted((c.RESULTS / "gate").glob("GATE_*.json"))}
    fits = sorted(c.FITS.glob("*/*/*/fold*/*/*/COMPLETE.json"))
    records = [c.read(p) for p in fits]
    protocol = c.read(c.BASE / "PROTOCOL.sha256.json")
    receipt = dict(utc=c.now(), workstream="E2_expression_factorial", protocol=protocol,
        protocol_unchanged=c.sha(c.BASE / "PROTOCOL.md") == protocol["sha256"], gates=gates,
        units_total=len(units), units_complete=len(done), fits_complete=len(fits),
        fits_not_converged=sum(not r["converged"] for r in records), encoder_forward_passes=0,
        unit_markers_sha256=done, files_sha256=files, status=c.read(c.BASE / "STATUS.json") if (c.BASE / "STATUS.json").exists() else None)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    c.write_new(c.E / f"RECEIPT_{stamp}.json", receipt)
    c.write_status(c.E / "RECEIPT.json", receipt)
    print("receipt", stamp, "units", len(done), "/", len(units), "fits", len(fits))


if __name__ == "__main__":
    main()
