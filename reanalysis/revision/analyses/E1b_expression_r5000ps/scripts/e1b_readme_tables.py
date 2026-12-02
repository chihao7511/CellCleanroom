"""Print the E1b result tables as markdown (rounding and layout only), next to the stored E1 values.
Usage: e1b_readme_tables.py [tables_dir]
"""
import sys
from pathlib import Path

import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import e1b_common as b

T = Path(sys.argv[1]) if len(sys.argv) > 1 else b.B / "results/tables"
E1T = b.E1 / "results/tables"
NAMES = {"expression_r5000ps": "Expression R5000-Ps (new)", "expression": "Expression (published)", "geneformer": "Geneformer",
         "scgpt": "scGPT", "uce4": "UCE-4L", "uce33": "UCE-33L"}
PRIMARY = dict(endpoint="equal_donor_macro_recall", scope="all_query")


def load(name, folder=T):
    return pd.read_csv(folder / (name + ".tsv"), sep="\t", keep_default_na=False, na_values=["NA"], dtype={"size_label": str})


def sel(frame, **kw):
    for key, value in kw.items():
        frame = frame[frame[key].eq(value)]
    return frame


def est(row, a="estimate", lo="ci_low", hi="ci_high", signed=True):
    f = "{:+.3f}" if signed else "{:.3f}"
    return f.format(row[a]) + " (" + f.format(row[lo]) + ", " + f.format(row[hi]) + ")"


def table(header, rows):
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for r in rows:
        print("| " + " | ".join(str(v) for v in r) + " |")
    print()


def main():
    curves, contrasts, trends, ranks, meta = (load(n) for n in ("size_curves_long", "size_contrasts_long", "size_trend_summary", "size_rank_order", "size_meta_new_arm"))
    e1_trends = load("size_trend_summary", E1T) if (E1T / "size_trend_summary.tsv").exists() else None
    cohorts = [x for x in b.COHORT_ORDER if x in set(curves.cohort)] or list(dict.fromkeys(curves.cohort))
    for cohort in cohorts:
        for axis, title in (("donors", "donor axis"), ("cells", "cells-per-donor axis")):
            cu = sel(curves, cohort=cohort, axis=axis, **PRIMARY)
            labels = list(dict.fromkeys(cu.size_label))
            m = sel(meta, cohort=cohort)
            m = pd.concat([m[m.axis.eq(axis)], m[m.axis.eq("full")]]).set_index("size_label")
            print(f"**(a) {cohort}, {title}: macro recall (95 % interval); training cells of the new arm in brackets**\n")
            table(["Representation"] + [f"{l} ({m.loc[l, 'mean_train_cells']:.0f})" for l in labels],
                  [[NAMES[r]] + [est(sel(cu, representation=r, size_label=l).iloc[0], signed=False) for l in labels] for r in b.SIX])
            print(f"**(b) {cohort}, {title}: encoder minus the new expression arm; (c) new arm minus published expression**\n")
            rows = []
            for left, right in [(r, b.ARM) for r in b.ENCODERS] + [(b.ARM, b.PUBLISHED)]:
                co = sel(contrasts, cohort=cohort, axis=axis, left=left, right=right, **PRIMARY)
                t = sel(trends, cohort=cohort, axis=axis, left=left, right=right, **PRIMARY).iloc[0]
                e1c = ""
                if e1_trends is not None and right == b.ARM and cohort in set(e1_trends.cohort):
                    x = sel(e1_trends, cohort=cohort, axis=axis, representation=left, **PRIMARY).iloc[0]
                    e1c = f"{x['change_full_minus_smallest']:+.3f}, {x['change_class']}"
                rows.append([f"{NAMES[left]} - {NAMES[right]}"] + [est(sel(co, size_label=l).iloc[0]) for l in labels]
                            + [est(t, "change_full_minus_smallest", "change_low", "change_high"), t["change_class"],
                               est(t, "slope_per_doubling", "slope_low", "slope_high"), "yes" if bool(t["same_status_at_every_size"]) else "no",
                               t["status_by_size"].replace("_expression", "").replace("_published", "").replace("not_distinguishable", "n.d.").replace(" | ", "; "), e1c])
            table(["Contrast"] + labels + ["change full - smallest", "class", "slope per doubling", "same status at all sizes", "status by size",
                                           "E1 (vs published): change, class"], rows)
            rk = sel(ranks, cohort=cohort, axis=axis)
            print(f"**(d) {cohort}, {title}: order of the six representations**\n")
            table(["size", "order (high to low)", "same as full"], [[x.size_label, x.order_high_to_low, x.same_order_as_full_size] for x in rk.itertuples()])
    ro, rc, rr = load("readout_long"), load("readout_contrasts_long"), load("readout_rank_order")
    for cohort in cohorts:
        print(f"**(e) {cohort}, readouts at full size: macro recall; encoder minus the new arm and new arm minus published, same readout**\n")
        rows = []
        for v in list(dict.fromkeys(sel(ro, cohort=cohort).variant)):
            a, c = sel(ro, cohort=cohort, variant=v, **PRIMARY), sel(rc, cohort=cohort, variant=v, **PRIMARY)
            rows.append([v, a.role.iloc[0]] + ["{:.3f}".format(sel(a, representation=r).estimate.iloc[0]) for r in b.SIX]
                        + [est(sel(c, left=r, right=b.ARM).iloc[0]) for r in b.ENCODERS] + [est(sel(c, left=b.ARM, right=b.PUBLISHED).iloc[0])])
        table(["variant (new arm)", "role"] + [NAMES[r] for r in b.SIX] + [NAMES[r] + " - new" for r in b.ENCODERS] + ["new - published"], rows)
        table(["variant", "order (high to low)"], [[x.variant, x.order_high_to_low] for x in sel(rr, cohort=cohort).itertuples()])
    inv = load("fit_inventory")
    lr = inv[inv.readout.eq("lr")]
    print("Units:", len(inv), "| LR fits:", len(lr), "not converged:", int((lr.converged.astype(str) != "True").sum()),
          "| CPU-hours (features + fits):", round((inv.seconds.sum() + inv.feature_seconds.sum()) / 3600, 1))
    nc = lr[lr.converged.astype(str) != "True"]
    if len(nc):
        print(nc.groupby(["cohort", "axis", "size_label"]).size().to_string())


if __name__ == "__main__":
    main()
