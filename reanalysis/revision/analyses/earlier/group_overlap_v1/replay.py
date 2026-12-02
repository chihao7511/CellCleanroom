"""Independent SQL reconstruction from fold membership, without predictions."""
import csv
import hashlib
import json
from pathlib import Path
import sqlite3
import sys

here = Path(__file__).resolve().parent
project = here.parent
out = here/"run01"


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def get(p):
    with p.open(newline="") as f:
        return list(csv.DictReader(f))


def verify():
    assert sys.platform == "linux" and not sys.flags.optimize
    completion = out/"COMPLETE.json"
    d = json.loads(completion.read_bytes())
    assert all(digest(out/k)==v for k,v in d["outputs"].items())
    assert all(digest(Path(k))==h for k,h in d["inputs"].items())
    db = sqlite3.connect(":memory:")
    db.executescript("""
    CREATE TABLE cells (task TEXT, id TEXT, site TEXT, person TEXT, label TEXT, PRIMARY KEY(task,id));
    CREATE TABLE folds (task TEXT, site TEXT, PRIMARY KEY(task,site));
    CREATE INDEX ds ON cells(task,person,site);
    CREATE INDEX ls ON cells(task,label,site);
    """)
    tasks = {r["task"] for r in get(out/"per_task.csv")}
    assert len(tasks)==7 and "skin_epithelial_control" not in tasks
    for t in tasks:
        # Aliases for the pancreas are immaterial here: this projection uses only
        # membership counts and source metadata; no prediction is joined on ID.
        records = get(project/"analysis_inputs"/"manifests"/(t+".csv"))
        db.executemany("INSERT INTO cells VALUES(?,?,?,?,?)",((t,r["cell_id"],r["tissue"],r["donor_id"],r["label"]) for r in records))
    f = project.parent/"scientific_repair_v1_20260928/common_fold_contract.csv"
    db.executemany("INSERT INTO folds VALUES(?,?)",((r["task"],r["group"]) for r in get(f) if r["task"] in tasks and r["split"]=="tissue_heldout"))
    calc = db.execute("""
    WITH x AS (SELECT c.*,
      EXISTS(SELECT 1 FROM cells o WHERE o.task=c.task AND o.person=c.person AND o.site<>c.site) AS seen,
      EXISTS(SELECT 1 FROM cells o WHERE o.task=c.task AND o.label=c.label AND o.site<>c.site) AS eligible
      FROM cells c JOIN folds f USING(task,site))
    SELECT task,site,COUNT(*),SUM(eligible),SUM(seen),SUM(eligible*seen) FROM x GROUP BY task,site
    """).fetchall()
    cols = ["test_cells","scored_cells","test_with_training_donor_id","scored_with_training_donor_id"]
    stored = get(out/"per_group.csv")
    assert sorted(calc)==sorted((r["task"],r["group"],*(int(r[c]) for c in cols)) for r in stored)
    for r in get(out/"per_task.csv"):
        group = [v for v in calc if v[0]==r["task"]]
        v = [sum(n[i] for n in group) for i in range(2,6)]
        assert len(group)==int(r["retained_group_folds"]) and v==[int(r[c]) for c in cols]
        assert db.execute("select count(distinct site) from cells where task=?",(r["task"],)).fetchone()[0] == int(r["recorded_groups"])
        assert round(100*v[3]/v[1],3)==float(r["pct_scored_with_training_donor_id"])
    result = {"status":"PASS_SEVEN_TASK_ELIGIBLE_GROUP_SCORING_DENOMINATORS","complete_sha256":digest(completion),
              "verifier_sha256":digest(Path(__file__)),"replayed_site_folds":len(calc),"distinct_tasks":len(tasks),
              "scored_ids_note":"Cells are distinct within each task across mutually exclusive site folds, not deduplicated across atlas families.",
              "biological_donor_identity_verified":False,"model_performance_claim":False}
    with (out/"INDEPENDENT_REPLAY.json").open("x") as h:
        json.dump(result,h,indent=2)
    print(json.dumps(result))


if __name__ == "__main__":
    verify()
