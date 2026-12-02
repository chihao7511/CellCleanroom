"""Print the README result tables (markdown) from results/tables. Formatting only; no computation beyond rounding.
Usage: e1_readme_tables.py [tables_dir]
"""
import sys
from pathlib import Path

import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import e1_common as c

T = Path(sys.argv[1]) if len(sys.argv) > 1 else c.E1 / "results/tables"
NAMES = {"expression": "Expression", "geneformer": "Geneformer", "scgpt": "scGPT", "uce4": "UCE-4L", "uce33": "UCE-33L"}
PRIMARY = dict(endpoint="equal_donor_macro_recall", scope="all_query")


def load(name):
    return pd.read_csv(T / (name + ".tsv"), sep="\t", keep_default_na=False, na_values=["NA"])


def sel(frame, **kw):
    for key, value in kw.items():
        frame = frame[frame[key].eq(value)]
    return frame


def est(row, a="estimate", lo="ci_low", hi="ci_high", signed=False):
    f = "{:+.3f}" if signed else "{:.3f}"
    return f.format(row[a]) + " (" + f.format(row[lo]) + ", " + f.format(row[hi]) + ")"


def table(header, rows):
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for r in rows:
        print("| " + " | ".join(str(v) for v in r) + " |")
    print()


def main():
    curves, contrasts, trends, ranks = load("size_curves_long"), load("size_contrasts_long"), load("size_trend_summary"), load("size_rank_order")
    cohorts = [x for x in c.COHORT_ORDER if x in set(curves.cohort)] or list(dict.fromkeys(curves.cohort))
    for cohort in cohorts:
        for axis, title in (("donors", "training donors (fraction of the fold's training donors)"), ("cells", "cells per training donor")):
            cu = sel(curves, cohort=cohort, axis=axis, **PRIMARY)
            labels = list(dict.fromkeys(cu.size_label))
            meta = cu.drop_duplicates("size_label").set_index("size_label")
            print(f"**{cohort}, {title}: macro recall (95 % interval)**\n")
            head = ["Representation"] + [f"{l} ({meta.loc[l, 'mean_train_donors']:.1f} donors, {meta.loc[l, 'mean_train_cells']:.0f} cells)" for l in labels]
            table(head, [[NAMES[r]] + [est(sel(cu, representation=r, size_label=l).iloc[0]) for l in labels] for r in c.REPS])
            co = sel(contrasts, cohort=cohort, axis=axis, **PRIMARY)
            print(f"**{cohort}, {title}: representation minus expression (95 % interval)**\n")
            tr = sel(trends, cohort=cohort, axis=axis, **PRIMARY).set_index("representation")
            rows = []
            for r in c.REPS[1:]:
                t = tr.loc[r]
                rows.append([NAMES[r]] + [est(sel(co, representation=r, size_label=l).iloc[0], signed=True) for l in labels]
                            + [est(t, "change_full_minus_smallest", "change_low", "change_high", True), t["change_class"],
                               est(t, "slope_per_doubling", "slope_low", "slope_high", True), "yes" if bool(t["same_status_at_every_size"]) else "no"])
            table(["Representation"] + labels + ["change full - smallest", "class", "slope per doubling", "same status at all sizes"], rows)
            rk = sel(ranks, cohort=cohort, axis=axis)
            table(["size", "order (high to low)", "same as full"], [[x.size_label, x.order_high_to_low, x.same_order_as_full_size] for x in rk.itertuples()])
    ro, rc, rr = load("readout_long"), load("readout_contrasts_long"), load("readout_rank_order")
    for cohort in cohorts:
        print(f"**{cohort}, readouts at full size: macro recall, and representation minus expression under the same readout**\n")
        variants = list(dict.fromkeys(sel(ro, cohort=cohort).variant))
        rows = []
        for v in variants:
            a, b = sel(ro, cohort=cohort, variant=v, **PRIMARY), sel(rc, cohort=cohort, variant=v, **PRIMARY)
            rows.append([v, a.role.iloc[0]] + ["{:.3f}".format(sel(a, representation=r).estimate.iloc[0]) for r in c.REPS]
                        + [est(sel(b, representation=r).iloc[0], signed=True) for r in c.REPS[1:]]
                        + [sel(rr, cohort=cohort, variant=v).order_high_to_low.iloc[0]])
        table(["variant", "role"] + [NAMES[r] for r in c.REPS] + [NAMES[r] + " - expr" for r in c.REPS[1:]] + ["order"], rows)
    tn = load("thread_noise")
    table(list(tn.columns), tn.values.tolist())
    inv = load("fit_inventory")
    lr = inv[inv.readout.eq("lr")]
    print("LR fits:", len(lr), "not converged:", int((lr.converged.astype(str) != "True").sum()), "| all units:", len(inv),
          "| CPU-hours (fit time only):", round(inv.seconds.sum() / 3600, 1))
    nc = lr[lr.converged.astype(str) != "True"]
    if len(nc):
        print(nc.groupby(["cohort", "representation", "axis", "size_label"]).size().to_string())


if __name__ == "__main__":
    main()
