#!/usr/bin/env python
"""C2 step 08 - print compact views of results/summary_long.tsv (reading aid only; no computation beyond formatting).
usage: 08_print_headline.py <coverage> <readout> [dataset_substring]"""
import sys, pandas as pd
pd.set_option("display.width", 260); pd.set_option("display.max_rows", 2000); pd.set_option("display.max_colwidth", 60)
C = "/path/to/cellcleanroom_work/work/revision/C2_perturbation"
cov, ro = sys.argv[1], sys.argv[2]; sub = sys.argv[3] if len(sys.argv) > 3 else ""
s = pd.read_csv(f"{C}/results/summary_long.tsv", sep="\t")
s = s[(s.coverage == cov) & (s.readout == ro) & (~s.arm.str.contains(r"_s[123]$")) & s.dataset.str.contains(sub, regex=False)]
for (ds, sp), g in s.groupby(["dataset", "split"], sort=False):
    raw = g[g.score_type == "raw"].pivot(index="arm", columns="metric", values="estimate").round(3)
    d = g[g.score_type == "delta_vs_mean"]
    d = d.assign(txt=d.estimate.map("{:+.3f}".format) + " [" + d.ci95_lo.map("{:+.3f}".format) + "," + d.ci95_hi.map("{:+.3f}".format) + "] " + d.label_vs_reference.str[:5])
    dd = d.pivot(index="arm", columns="metric", values="txt")
    out = raw.add_prefix("raw:").join(dd.add_prefix("d_vs_mean:"))
    print(f"\n=== {ds} | {sp} | {cov} | {ro} | n_test={g.n_test_perturbations.iloc[0]} | median n_train={g.median_n_train.dropna().median():.0f} | CI unit={g.ci_unit.iloc[0]}")
    print(out.sort_values("raw:l2_top1000").to_string())
