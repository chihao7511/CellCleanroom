"""Fresh local readback of the transferred common-report receipts and tables."""
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

D = Path(__file__).resolve().parent
R = D.parent
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
read = lambda p: json.loads(p.read_bytes())


def check(ok, why):
    if not ok:
        raise ValueError(why)


def rows(p):
    with p.open(newline="") as f:
        return list(csv.DictReader(f))


def main():
    pins = read(D / "SOURCES.json")
    for name, digest in pins.items():
        check(sha(D / name) == digest, name)
    full = D / "external_annotation_v2"
    complete = read(full / "common_primary/COMPLETE.json")
    gate = read(full / "COMMON_REPORT_GATE.json")
    check(gate["status"] == "ALL_PRIMARY_ARMS_VERIFIED_COMMON_REPORT_ELIGIBLE", "gate")
    check(complete["status"] == "COMPLETE_ALL_PRIMARY_ANNOTATION_ARMS", "common completion")
    check(gate["verified_arms"] == complete["verified_arms"], "common bindings")
    merged = rows(full / "common_primary/verified_endpoints_and_contrasts.csv")
    check(len(merged) == complete["rows"] == 516, "common rows")
    for method, binding in gate["verified_arms"].items():
        base = (R / "external_annotation_v2/arms/expression" if method == "expression" else
                R / "hiha64k_verified_readback_v1" / method)
        fit, summary, table = ((base / "INDEPENDENT_VERIFICATION.json", base / "summary_v1/INDEPENDENT_VERIFICATION.json", base / "summary_v1/summary.csv")
                               if method == "expression" else
                               (base / "fit_verification.json", base / "summary_verification.json", base / "summary.csv"))
        check(binding == {"arm_verification_sha256": sha(fit), "summary_verification_sha256": sha(summary)}, "individual proofs")
        check([{k: v for k, v in row.items() if k != "arm"} for row in merged if row["arm"] == method] == rows(table), "individual rows")
    prefix = D / "external_annotation_prefix24_v1/matched_results_v1"
    done, verified = [read(prefix / n) for n in ("COMPLETE.json", "INDEPENDENT_VERIFICATION.json")]
    check(verified["status"] == "PASS" and verified["summary_complete_sha256"] == sha(prefix / "COMPLETE.json"), "prefix verification chain")
    check(not done["pending_models"] and set(done["available_models"]) == set(gate["verified_arms"]), "prefix coverage")
    for name, count in (("summary.csv", 120), ("paired_contrasts.csv", 108)):
        check(sha(prefix / name) == done["outputs"][name] and len(rows(prefix / name)) == count, name)
    result = dict(status="PASS_COMMON_REPORT_LOCAL_READBACK", utc=datetime.now(timezone.utc).isoformat(),
                  source_manifest_sha256=sha(D / "SOURCES.json"), local_artifacts=len(pins),
                  verified_individual_arms=5, exact_merged_rows=516, prefix_summary_rows=120, prefix_contrast_rows=108,
                  prefix_is_nested_not_independent=True, numerical_replay_performed_here=False,
                  scientific_approval=False, verifier_sha256=sha(Path(__file__)))
    with (D / "VERIFIED.json").open("x") as f:
        json.dump(result, f, indent=2); f.write("\n")
    print(result)


if __name__ == "__main__":
    main()
