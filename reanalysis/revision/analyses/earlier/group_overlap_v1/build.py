"""Fraction of actually scored site-holdout cells whose donor ID occurs in training."""
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BASE = ROOT.parent / "scientific_repair_v1_20260928"
TASKS = ("b_cell","myeloid","t_innate","gse84133_pancreas_donor_buffer",
         "plasma_b_gi_secondary_control","tabula_sapiens_skin","tabula_sapiens_endothelium_warning")
PINS = {}


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def rows(p):
    op = gzip.open if p.suffix == ".gz" else open
    with op(p, "rt", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(p, values):
    with p.open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(values[0]))
        w.writeheader()
        w.writerows(values)


def main():
    assert sys.platform == "linux" and not sys.flags.optimize
    audit = ROOT / "groups_factorial_work/audit_01"
    index = audit / "SOURCE_HASHES.csv"
    assert sha(index) == "140c2a92b47e4b02e3783fb8d6f2c2704dc6445bd3581160208be3c1173157d9"
    frozen = {r["path"]:r["sha256"] for r in rows(index)}
    def load(p):
        assert sha(p) == frozen[str(p)], p
        PINS[str(p)] = frozen[str(p)]
        return rows(p)
    eligibility = load(BASE/"common_fold_contract.csv")
    old = audit / "nominal_group_audit.csv"
    assert sha(old) == "a39ea8e03272aaef98588e99cc4c9c885e3cb512d78fbc347451c6703b7f38f6"
    old_rows = {(r["task"],r["group"]):r for r in rows(old)}
    bygroup, bytask = [], []
    for task in TASKS:
        data = ROOT/"analysis_inputs"
        m = load(data/"manifests"/(task+".csv"))
        if task.startswith("gse84133"):
            source = load(BASE/"baseline_reruns"/(task+"__counts")/"resolved_cell_manifest.csv")
            assert len(source)==len(m)
            assert all((a["cell_id"] in (b["cell_id"],b["legacy_cell_id"])) and all(a[k]==b[k] for k in ("label","donor_id","tissue")) for a,b in zip(m,source))
            m = source
        mm = {r["cell_id"]:r for r in m}
        assert len(mm) == len(m)
        pred = [r for r in load(data/"runs"/(task+"__counts")/"predictions.csv.gz") if r["split"]=="tissue_heldout"]
        groups = {r["group"]:r for r in eligibility if r["task"]==task and r["split"]=="tissue_heldout"}
        assert set(groups) == {r["group"] for r in pred}
        assert len({r["cell_id"] for r in pred}) == len(pred)
        total = Counter()
        for group, fold in sorted(groups.items()):
            test = [r for r in pred if r["group"]==group]
            train = [r for r in m if r["tissue"]!=group]
            train_donors = {r["donor_id"] for r in train}
            train_labels = {r["label"] for r in train}
            assert {r["cell_id"] for r in test} == {r["cell_id"] for r in m if r["tissue"]==group}
            counts = Counter()
            for item in test:
                r = mm[item["cell_id"]]
                seen = r["donor_id"] in train_donors
                supported = r["label"] in train_labels
                assert item["true_label"]==r["label"] and item["eligible_closed_set"]==str(int(supported))
                counts.update({"test_cells":1,"scored_cells":int(supported),
                               "test_with_training_donor_id":int(seen),
                               "scored_with_training_donor_id":int(seen and supported)})
            assert int(fold["n_evaluated"]) == counts["scored_cells"]
            prior = old_rows[task,group]
            assert prior["retained_group_fold"]=="True" and counts["test_cells"]==int(prior["cells"])
            assert counts["test_with_training_donor_id"]==int(prior["cells_with_donor_in_training"])
            total.update(counts)
            bygroup.append(dict(task=task,group=group,**counts))
        bytask.append(dict(task=task,retained_group_folds=len(groups),recorded_groups=len({r["tissue"] for r in m}),**total,
                           pct_scored_with_training_donor_id=round(100*total["scored_with_training_donor_id"]/total["scored_cells"],3)))
    out = HERE/"run01"
    out.mkdir(exist_ok=False)
    write_csv(out/"per_group.csv",bygroup)
    write_csv(out/"per_task.csv",bytask)
    evidence = {"status":"DESCRIPTIVE_RECONSTRUCTION_PENDING_INDEPENDENT_REPLAY","code":sha(Path(__file__)),
                "frozen_input_index":sha(index),"historical_group_audit":sha(old),"inputs":PINS,
                "outputs":{k:sha(out/k) for k in ("per_group.csv","per_task.csv")},
                "scope":"Seven retained historical tasks. Denominator = unique closed-set-scored cells in eligible recorded group folds of each task. No across-task pooling. Same recorded donor ID is not verification of an independent biological person.",
                "encoder_or_probe_runs":0,"ganier_task_included":False}
    (out/"COMPLETE.json").write_text(json.dumps(evidence,indent=2))


if __name__ == "__main__":
    main()
