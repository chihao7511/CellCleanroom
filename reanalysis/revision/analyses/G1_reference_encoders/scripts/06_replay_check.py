"""G1 independent replay of the scoring (separate process, no code shared with 05_score.py or g1_common.py).

Recomputes from the stored prediction arrays: both endpoints for every unit (scikit-learn / pandas), their intervals and
every primary contrast with its interval (explicit loop over the 5,000 donor draws on per-donor tables built with
pandas.crosstab), the status of every contrast, the number of direction changes and the Kendall distances.
Compares with results/tables. Usage: <venv-geneformer python> -B scripts/06_replay_check.py [tables-dir fits-dir]"""
import hashlib
import itertools
import json
import os
import sys
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
sys.dont_write_bytecode = True
import numpy as np
import pandas as pd
from sklearn.metrics import recall_score

G1 = Path(__file__).resolve().parent.parent
TABLES = Path(sys.argv[1]) if len(sys.argv) > 1 else G1 / "results/tables"
FITS = Path(sys.argv[2]) if len(sys.argv) > 2 else G1 / "results/fits"
REFS = ["Misharin_Budinger_2018", "Lafyatis_Rojas_2019", "Teichmann_Meyer_2019", "Meyer_2021", "Schiller_2021"]
LABELS = sorted(["AT2", "Dendritic cells", "EC venous", "Fibroblasts", "Macrophages", "Monocytes", "Secretory", "T cell lineage"])
SIX = ["expr_P", "expr_S", "geneformer", "scgpt", "uce4", "uce33"]
ENC, EXPR = SIX[2:], SIX[:2]
TOL = 1e-9

query = pd.read_csv(G1 / "data/query/query_cells.csv", dtype=str)
truth = query.label.to_numpy()
donors = sorted(set(query.donor_id))
draws = np.random.default_rng(20261129).integers(0, len(donors), size=(5000, len(donors)))
stat, boots = {}, {}
for arm in SIX:
    for comp in ("native", "matched"):
        for ref in REFS:
            pred = np.array(LABELS)[np.load(FITS / arm / f"{comp}__{ref}.npz")["pred"].astype(int)]
            frame = pd.DataFrame(dict(donor=query.donor_id.to_numpy(), truth=truth, hit=(pred == truth).astype(int)))
            acc = frame.groupby("donor").hit.mean().reindex(donors).to_numpy()
            support = pd.crosstab(frame.donor, frame.truth).reindex(index=donors, columns=LABELS, fill_value=0).to_numpy()
            hits = frame[frame.hit == 1].groupby(["donor", "truth"]).size().unstack(fill_value=0).reindex(index=donors, columns=LABELS, fill_value=0).to_numpy()
            stat[(arm, comp, ref)] = dict(donor_equal_accuracy=float(np.mean(acc)), macro_recall=float(recall_score(truth, pred, labels=LABELS, average="macro", zero_division=0)))
            b_acc, b_mr = np.empty(5000), np.empty(5000)
            for i in range(5000):
                d = draws[i]
                b_acc[i] = acc[d].mean()
                s, h = support[d].sum(0), hits[d].sum(0)
                b_mr[i] = np.mean(h[s > 0] / s[s > 0])
            boots[(arm, comp, ref)] = dict(donor_equal_accuracy=b_acc, macro_recall=b_mr)

scores = pd.read_csv(TABLES / "scores_long.tsv", sep="\t", keep_default_na=False)
contrasts = pd.read_csv(TABLES / "contrasts_long.tsv", sep="\t", keep_default_na=False)
worst = dict(score=0.0, score_ci=0.0, contrast=0.0, contrast_ci=0.0)
checked = dict(scores=0, contrasts=0)
status_mismatch = 0
con = {}
for (arm, comp, ref), v in stat.items():
    for e in ("donor_equal_accuracy", "macro_recall"):
        row = scores[(scores.arm == arm) & (scores.composition == comp) & (scores.reference == ref) & (scores.endpoint == e)]
        assert len(row) == 1
        lo, hi = np.quantile(boots[(arm, comp, ref)][e], [0.025, 0.975])
        worst["score"] = max(worst["score"], abs(float(row.value.iloc[0]) - v[e]))
        worst["score_ci"] = max(worst["score_ci"], abs(float(row.ci95_low.iloc[0]) - lo), abs(float(row.ci95_high.iloc[0]) - hi))
        checked["scores"] += 1
for enc in ENC:
    for expr in EXPR:
        for comp in ("native", "matched"):
            for ref in REFS:
                for e in ("donor_equal_accuracy", "macro_recall"):
                    d = stat[(enc, comp, ref)][e] - stat[(expr, comp, ref)][e]
                    lo, hi = np.quantile(boots[(enc, comp, ref)][e] - boots[(expr, comp, ref)][e], [0.025, 0.975])
                    st = "above" if lo > 0 else ("below" if hi < 0 else "includes_0")
                    con[(enc, expr, comp, ref, e)] = (d, st)
                    row = contrasts[(contrasts.contrast == "encoder_minus_expression") & (contrasts.arm_a == enc) & (contrasts.arm_b == expr) & (contrasts.composition == comp)
                                    & (contrasts.reference == ref) & (contrasts.endpoint == e)]
                    assert len(row) == 1
                    worst["contrast"] = max(worst["contrast"], abs(float(row.difference.iloc[0]) - d))
                    worst["contrast_ci"] = max(worst["contrast_ci"], abs(float(row.ci95_low.iloc[0]) - lo), abs(float(row.ci95_high.iloc[0]) - hi))
                    status_mismatch += int(row.status.iloc[0] != st)
                    checked["contrasts"] += 1
strong = 0
for enc in ENC:
    for expr in EXPR:
        for comp in ("native", "matched"):
            for e in ("donor_equal_accuracy", "macro_recall"):
                for a, b in itertools.combinations(REFS, 2):
                    (da, sa), (db, sb) = con[(enc, expr, comp, a, e)], con[(enc, expr, comp, b, e)]
                    strong += int(da * db < 0 and sa != "includes_0" and sb != "includes_0")
changes = pd.read_csv(TABLES / "direction_changes.tsv", sep="\t")
stored_strong = int(changes.direction_change_both_intervals_exclude_0.astype(str).str.lower().eq("true").sum())
ranks = pd.read_csv(TABLES / "rank_orders.tsv", sep="\t", keep_default_na=False)
kendall_mismatch = 0
for comp in ("native", "matched"):
    for e in ("donor_equal_accuracy", "macro_recall"):
        for a, b in itertools.combinations(REFS, 2):
            n = sum((stat[(x, comp, a)][e] - stat[(y, comp, a)][e]) * (stat[(x, comp, b)][e] - stat[(y, comp, b)][e]) < 0 for x, y in itertools.combinations(SIX, 2))
            row = ranks[(ranks.record == "kendall_distance") & (ranks.composition == comp) & (ranks.endpoint == e) & (ranks.reference == a) & (ranks.reference_B == b)]
            assert len(row) == 1
            kendall_mismatch += int(int(float(row.value.iloc[0])) != n)
ok = max(worst.values()) <= TOL and status_mismatch == 0 and strong == stored_strong and kendall_mismatch == 0
result = dict(status="PASS_INDEPENDENT_REPLAY" if ok else "FAIL", tolerance=TOL, checked=checked, max_abs_difference=worst, contrast_status_mismatches=status_mismatch,
              direction_changes_replayed=strong, direction_changes_stored=stored_strong, kendall_distance_mismatches=kendall_mismatch,
              code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), tables=str(TABLES))
with open(TABLES / "INDEPENDENT_REPLAY.json", "x") as f:
    json.dump(result, f, indent=1)
    f.write("\n")
print(json.dumps(result, indent=1))
sys.exit(0 if ok else 4)
