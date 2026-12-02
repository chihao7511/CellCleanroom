"""Prints the main numbers of results/tables as Markdown (percentage points). Reads tables only; computes nothing new."""
import sys
from pathlib import Path

import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import e2common as c

T = c.RESULTS / "tables"
rd = lambda n: pd.read_csv(T / f"{n}.tsv", sep="\t")
pt = lambda v: f"{100 * v:+.2f}"
ci = lambda r, e="estimate", lo="ci_low", hi="ci_high": f"{100 * r[e]:+.2f} ({100 * r[lo]:+.2f}, {100 * r[hi]:+.2f})"
lv = lambda r, e="estimate", lo="ci_low", hi="ci_high": f"{100 * r[e]:.2f} ({100 * r[lo]:.2f}, {100 * r[hi]:.2f})"


def main(endpoint="macro_recall", role="fine (primary)"):
    cells, eff, var, rng = rd("cells_long"), rd("effects_long"), rd("variance_shares"), rd("range")
    enc, encs, encr, res = rd("encoder_vs_cells_long"), rd("encoder_vs_cells_summary"), rd("encoder_reference"), rd("restriction_long")
    f = lambda t: t[(t.endpoint == endpoint) & (t.level_role == role)]
    cells, eff, var, rng, enc, encs, encr, res = map(f, (cells, eff, var, rng, enc, encs, encr, res))
    cohorts = [k for k in c.COHORTS if k in set(cells.cohort)]
    print(f"### Endpoint: {endpoint}, label level: {role}\n")
    print("#### Design cells (estimate, 95 % interval), genes `G` | 50 PCs of standardized genes `Ps` | 50 PCs of unscaled genes `Pu`\n")
    for k in cohorts:
        t = cells[cells.cohort == k]
        print(f"**{k}**\n\n| normalization | selection | G | Ps | Pu |\n|---|---|---|---|---|")
        for n in c.NORMS:
            for s in c.SELS:
                row = []
                for r in c.REPS:
                    x = t[(t.normalization == n) & (t.gene_selection == s) & (t.representation == r)].iloc[0]
                    flag = " **published**" if x.is_published_cell else ""
                    nc = f" [{int(x.nonconverged_folds)} folds not converged]" if x.nonconverged_folds else ""
                    row.append(lv(x) + flag + nc)
                print(f"| {n} | {s} | " + " | ".join(row) + " |")
        print()
    def table(title, fam, keep=None):
        print(f"#### {title}\n\n| contrast | " + " | ".join(cohorts) + " |\n|---|" + "---|" * len(cohorts))
        t = eff[eff.family == fam]
        for (factors, label), g in t.groupby(["factors", "contrast"], sort=False):
            if keep and not keep(factors, label):
                continue
            print(f"| {factors}: {label} | " + " | ".join(ci(g[g.cohort == k].iloc[0]) for k in cohorts) + " |")
        print()
    table("Marginal means (per cent)", "marginal_mean")
    table("Main effects, averaged over the other two factors", "main_effect_contrast")
    table("Simple effects at the published cell", "simple_effect_at_published_cell")
    table("Binary 2^5 effects: main effects and two-way interactions", "binary_factorial_effect", lambda fa, la: la.count(" x ") <= 1)
    table("Binary 2^5 effects: three-way and higher", "binary_factorial_effect", lambda fa, la: la.count(" x ") >= 2)
    table("Two-way interactions against the published levels", "two_way_interaction")
    table("Three-way interaction against the published levels", "three_way_interaction")
    table("Contrasts of the earlier two-factor skin experiment, all cohorts", "earlier_two_factor_contrasts_standardized_genes")
    table("Supplementary PCA variant", "supplementary_pca_variant")
    print("#### Variance decomposition of the 32 primary cell means (share, 95 % interval; RMS deviation in points)\n")
    print("| term | " + " | ".join(cohorts) + " |\n|---|" + "---|" * len(cohorts))
    for term, g in var.groupby("term", sort=False):
        out = []
        for k in cohorts:
            x = g[g.cohort == k].iloc[0]
            out.append(f"{100 * x.share_of_between_cell_variance:.1f} % ({100 * x.share_ci_low:.1f}, {100 * x.share_ci_high:.1f}); RMS {100 * x.rms_deviation:.2f} ({100 * x.rms_ci_low:.2f}, {100 * x.rms_ci_high:.2f})")
        print(f"| {term} | " + " | ".join(out) + " |")
    print("\n#### Range across the design\n")
    for _, x in rng.iterrows():
        print(f"- **{x.cohort}**, {x.cell_set}: best {x.best_cell} {100 * x.best_estimate:.2f}, worst {x.worst_cell} {100 * x.worst_estimate:.2f}, "
              f"range {100 * x.range:.2f} (resampled max-min {100 * x.range_ci_low_resampled_max_minus_min:.2f}, {100 * x.range_ci_high_resampled_max_minus_min:.2f}; "
              f"fixed best/worst {100 * x.range_ci_low_fixed_best_and_worst:.2f}, {100 * x.range_ci_high_fixed_best_and_worst:.2f}); published {100 * x.published_estimate:.2f}, "
              f"rank {int(x.published_rank_among_primary)} of 32, published minus best {100 * x.published_minus_best:+.2f} "
              f"({100 * x.published_minus_best_ci_low:+.2f}, {100 * x.published_minus_best_ci_high:+.2f})")
    print("\n#### Encoder minus expression: stored value at the published cell, and across the design\n")
    print("| cohort | encoder | stored (published cell) | recomputed = stored | min over 32 | max over 32 | cells encoder higher / interval includes 0 / lower (32) | same (48) |\n|---|---|---|---|---|---|---|---|")
    for k in cohorts:
        for e in c.ENCODERS:
            r = encr[(encr.cohort == k) & (encr.encoder == e)].iloc[0]
            s32 = encs[(encs.cohort == k) & (encs.encoder == e) & (encs.cell_set == "32 primary cells")].iloc[0]
            s48 = encs[(encs.cohort == k) & (encs.encoder == e) & (encs.cell_set == "all 48 cells")].iloc[0]
            stored = (f"{100 * r.stored_encoder_minus_expression:+.2f} ({100 * r.stored_ci_low:+.2f}, {100 * r.stored_ci_high:+.2f})"
                      if pd.notna(r.stored_ci_low) else f"{100 * r.stored_encoder_minus_expression:+.2f}")
            print(f"| {k} | {e} | {stored} | {r.recomputed_equals_stored} | {pt(s32.min_contrast)} | {pt(s32.max_contrast)} | "
                  f"{s32.cells_encoder_higher} / {s32.cells_interval_includes_0} / {s32.cells_encoder_lower} | "
                  f"{s48.cells_encoder_higher} / {s48.cells_interval_includes_0} / {s48.cells_encoder_lower} |")
    print("\n#### Published recipe restricted to each encoder's genes (change from the unrestricted published cell)\n")
    print("| cohort | vocabulary | genes | published 1,000 genes inside | restricted matrix (primary) | full library totals (sensitivity) |\n|---|---|---|---|---|---|")
    for k in cohorts:
        for v in c.VOCABS:
            t = res[(res.cohort == k) & (res.vocabulary == v)]
            if not len(t):
                continue
            a, b = t[t.denominators == "restricted"].iloc[0], t[t.denominators == "full"].iloc[0]
            print(f"| {k} | {v} | {a.genes_in_universe} of {a.source_genes} | {a.published_panel_genes_inside_vocabulary_mean_of_1000:.1f} | "
                  f"{ci(a, 'change_from_unrestricted', 'change_ci_low', 'change_ci_high')} | {ci(b, 'change_from_unrestricted', 'change_ci_low', 'change_ci_high')} |")
    print()


def coverage():
    cov, st = rd("coverage_long"), rd("coverage_status")
    print("### Coverage and retention\n")
    print(st.to_string(index=False))
    print("\n| cohort | model | vocabulary share of counts: median (2.5–97.5 %) | input share of counts: median (2.5–97.5 %) | "
          "accepted genes detected: median | genes in input: median | cells limited by input construction |\n|---|---|---|---|---|---|---|")
    a = cov[cov.stratum == "all cells"]
    for (k, m), g in a.groupby(["cohort", "model"], sort=False):
        x = g.set_index("metric")
        f = lambda r: f"{100 * r['median']:.1f} ({100 * r['p2_5']:.1f}–{100 * r['p97_5']:.1f})"
        print(f"| {k} | {m} | {f(x.loc['vocab_count_share'])} | {f(x.loc['input_count_share'])} | {x.loc['accepted_detected_genes', 'median']:.0f} | "
              f"{x.loc['input_genes', 'median']:.0f} | {int(x.loc['input_genes', 'cells_limited_by_input_construction'])} of {int(x.loc['input_genes', 'cells'])} |")
    print("\nPer broad lineage: median input share of counts, per cent (min–max of lineage medians given first)\n")
    b = cov[(cov.stratum != "all cells") & (cov.metric == "input_count_share")]
    for (k, m), g in b.groupby(["cohort", "model"], sort=False):
        g = g.sort_values("median")
        print(f"- {k}, {m}: {100 * g['median'].min():.1f}–{100 * g['median'].max():.1f}; " + "; ".join(f"{r.stratum} {100 * r['median']:.1f} (n={r.cells})" for _, r in g.iterrows()))
    v = cov[(cov.stratum != "all cells") & (cov.metric == "vocab_count_share")]
    print("\nPer broad lineage: median vocabulary share of counts, per cent\n")
    for (k, m), g in v.groupby(["cohort", "model"], sort=False):
        g = g.sort_values("median")
        print(f"- {k}, {m}: {100 * g['median'].min():.1f}–{100 * g['median'].max():.1f}; " + "; ".join(f"{r.stratum} {100 * r['median']:.1f}" for _, r in g.iterrows()))


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("all", "fine"):
        main()
    if what in ("all", "accuracy"):
        main("accuracy")
    if what in ("all", "coarse"):
        main("macro_recall", "coarse (secondary)")
    if what in ("all", "coverage"):
        coverage()
