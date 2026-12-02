"""C1b step 13 (new in C1b): the three cross-cohort statements of PROTOCOL.md section 9, evaluated with one fixed rule on the
assembled tables of lung (this workstream) and, for reference, of blood and skin (C1 tables, read-only). Bookkeeping only:
differences of already assembled aggregates; no metric is recomputed."""
import pandas as pd
from c1_common import R, RES, PREFIX

SRC = {"hiha": (R / "revision/C1_integration/results/tables", "C1", "batch_id", "AIFI_L2"),
       "skin": (R / "revision/C1_integration/results/tables", "C1", "donor_id", "Cell_type_granular_v2"),
       "lung": (RES / "tables", PREFIX, "donor_id", "fine_label")}
AGGS = ["agg_total_primary", "agg_batch_primary", "agg_bio_primary"]
ENC = ["geneformer_v1", "scgpt_cp", "uce_4l", "uce_33l"]
EQ_TOL = 0.05; MIN_SAME_SIGN = 18


def comparisons(bk):
    pca, har, scvi = "expression_pca", f"expression_pca__harmony__{bk}", f"expression_scvi__{bk}"
    c = [("A_geneformer_scgpt_below_pca", "below", e, pca) for e in ["geneformer_v1", "scgpt_cp"]]
    c += [("B_uce_about_equal_to_pca_and_scvi", "about_equal", e, ref) for e in ["uce_4l", "uce_33l"] for ref in [pca, scvi]]
    c += [("C_harmony_on_pca_above_every_uncorrected_encoder", "above", har, e) for e in ENC]
    return c


def verdict(kind, d_full, n_pos, n_neg, n):
    if kind == "about_equal":
        return "HOLDS" if abs(d_full) <= EQ_TOL else ("NOT_EQUAL_x_higher" if d_full > 0 else "NOT_EQUAL_x_lower")
    want_pos = kind == "above"
    same = n_pos if want_pos else n_neg; opp = n_neg if want_pos else n_pos
    if (d_full > 0) == want_pos and d_full != 0 and same >= MIN_SAME_SIGN:
        return "HOLDS"
    if (d_full > 0) != want_pos and d_full != 0 and opp >= MIN_SAME_SIGN:
        return "REVERSED"
    return "NOT_CLEAR"


rows = []
for cohort, (tdir, prefix, bk, lk) in SRC.items():
    S = pd.read_csv(tdir / f"{prefix}_metrics_long.tsv", sep="\t"); X = pd.read_csv(tdir / f"{prefix}_resample_values_long.tsv", sep="\t")
    S = S[(S.cohort == cohort) & (S.batch_key == bk) & (S.label_key == lk) & S.metric.isin(AGGS)]
    X = X[(X.cohort == cohort) & (X.batch_key == bk) & (X.label_key == lk) & X.metric.isin(AGGS)]
    full = S.pivot(index="rep_id", columns="metric", values="value_full_cells")
    for stmt, kind, x, y in comparisons(bk):
        for agg in AGGS:
            rs = X[X.metric == agg].pivot(index="resample", columns="rep_id", values="value")
            d = (rs[x] - rs[y]).dropna(); d_full = float(full.loc[x, agg] - full.loc[y, agg])
            n_pos, n_neg = int((d > 0).sum()), int((d < 0).sum())
            rows.append(dict(cohort=cohort, batch_key=bk, label_key=lk, statement=stmt, expectation=kind, x=x, y=y, aggregate=agg,
                             x_full_cells=float(full.loc[x, agg]), y_full_cells=float(full.loc[y, agg]), diff_x_minus_y_full_cells=d_full,
                             resample_n=int(len(d)), diff_resample_median=float(d.median()), diff_resample_min=float(d.min()),
                             diff_resample_max=float(d.max()), resample_n_diff_positive=n_pos, resample_n_diff_negative=n_neg,
                             verdict_fixed_rule=(verdict(kind, d_full, n_pos, n_neg, len(d)) if agg == "agg_total_primary" else "")))
T = pd.DataFrame(rows)
T.to_csv(RES / "tables" / f"{PREFIX}_pattern_check_three_cohorts.tsv", sep="\t", index=False, float_format="%.6g")
t = T[T["aggregate"] == "agg_total_primary"]
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200)
print("=== section 9 statements, Total (primary aggregate, primary keys): x minus y, full cells [resamples positive/negative] verdict ===")
for stmt, g in t.groupby("statement", sort=True):
    print("\n" + stmt)
    for _, r in g.iterrows():
        print(f"  {r.cohort:5s} {r.x:38s} - {r.y:28s} {r.diff_x_minus_y_full_cells:+.3f} [{r.resample_n_diff_positive}/{r.resample_n_diff_negative} of {r.resample_n}] {r.verdict_fixed_rule}")
print("\nstatement-level summary (HOLDS only if every comparison of the statement holds):")
print(t.groupby(["statement", "cohort"]).verdict_fixed_rule.agg(lambda v: "HOLDS" if (v == "HOLDS").all() else "DOES_NOT_HOLD_IN_FULL(" + ",".join(sorted(set(v))) + ")").unstack().to_string())
