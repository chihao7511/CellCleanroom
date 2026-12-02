"""Renders results/tables as Markdown (percentage points) into results/SUMMARY_TABLES.md. Reads tables only."""
import sys
from pathlib import Path

import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import e3common as c

T = c.RESULTS / "tables"
rd = lambda n: pd.read_csv(T / f"{n}.tsv", sep="\t")
NAME = {"geneformer": "Geneformer", "scgpt": "scGPT", "uce4": "UCE 4-layer", "uce33": "UCE 33-layer"}
MASK = {"geneformer_v1": "Geneformer input", "scgpt_cp": "scGPT input", "uce": "UCE input"}


def ci(e, lo, hi, signed=True):
    if pd.isna(e):
        return "—"
    f = "{:+.2f}" if signed else "{:.2f}"
    return f"{f.format(100 * e)} ({f.format(100 * lo)}, {f.format(100 * hi)})"


def main():
    out = []
    arms, con, main, masks, inv = rd("arms_long"), rd("contrasts_long"), rd("MAIN_NUMBERS"), rd("mask_summary"), rd("fit_inventory")
    cohorts = [k for k in c.COHORTS if k in set(arms.cohort)]
    out.append("# E3 summary tables (percentage points; 95 % donor-resampling intervals)\n")
    out.append("## Masks\n\n| cohort | model input | genes per cell: median (min–max) | median count share | cells with share identical to E2 (second evaluation) | replay exact cells | gate |\n|---|---|---|---|---|---|---|")
    for _, r in masks.iterrows():
        out.append(f"| {r.cohort} | {MASK[r.model]} | {r.genes_per_cell_median:.0f} ({r.genes_per_cell_min}–{r.genes_per_cell_max}) | {100 * r.median_count_share:.1f} % | "
                   f"{r.cells_share_identical_to_e2_second_evaluation:.0f} of {r.cells} (first evaluation {r.cells_share_identical_to_e2_first_evaluation}) | {r.replay_exact_cells} | {r.status} ({r.status_basis}) |")
    for endpoint, role in (("macro_recall", "fine (primary)"), ("accuracy", "fine (primary)"), ("macro_recall", "coarse (secondary)")):
        a = arms[(arms.endpoint == endpoint) & (arms.level_role == role)]
        k = con[(con.endpoint == endpoint) & (con.level_role == role)]
        out.append(f"\n## Endpoint {endpoint}, label level {role}\n")
        out.append("### Arms\n\n| cohort | configuration | unmasked, 1 thread | unmasked, stored threads (published) | " +
                   " | ".join(f"masked to {MASK[m]} (masked totals) | same, unmasked totals" for m in c.MODELS) + " |\n|---|---|---|---|" + "---|---|" * 3)
        for coh in cohorts:
            for config in c.CONFIGS:
                g = a[(a.cohort == coh)]
                def cell(mask, lib, arm):
                    r = g[(g["mask"] == mask) & (g.library_size == lib) & (g.arm == arm)]
                    return ci(r.estimate.iloc[0], r.ci_low.iloc[0], r.ci_high.iloc[0], signed=False) if len(r) else "—"
                row = [cell("none", "none", config), cell("none", "none", "P_anchor") if config == "P" else "—"]
                for m in c.MODELS:
                    row += [cell(m, "masked_totals", config), cell(m, "unmasked_totals", config)]
                out.append(f"| {coh} | {config} | " + " | ".join(row) + " |")
        out.append("\n### Masked minus unmasked expression\n\n| cohort | configuration | " + " | ".join(f"{MASK[m]}: masked totals | unmasked totals" for m in c.MODELS) + " |\n|---|---|" + "---|---|" * 3)
        for coh in cohorts:
            for config in c.CONFIGS:
                row = []
                for m in c.MODELS:
                    for lib in c.VARIANTS:
                        r = k[(k.cohort == coh) & (k.family == "masked_minus_unmasked") & (k.configuration == config) & (k["mask"] == m) & (k.library_size == lib)]
                        row.append(ci(r.estimate.iloc[0], r.ci_low.iloc[0], r.ci_high.iloc[0]) if len(r) else "—")
                out.append(f"| {coh} | {config} | " + " | ".join(row) + " |")
        if role == "fine (primary)":
            mm = main[main.endpoint == endpoint]
            out.append("\n### Encoder against the unmasked and the own-input-masked baseline (primary variant: masked totals)\n\n"
                       "| cohort | configuration | encoder | encoder − unmasked | masked − unmasked | encoder − masked | deficit removed | reading | sensitivity (unmasked totals): encoder − masked, reading |\n|---|---|---|---|---|---|---|---|---|")
            for _, r in mm.iterrows():
                frac = "—" if pd.isna(r.get("fraction_of_deficit_removed")) else f"{100 * r.fraction_of_deficit_removed:.0f} % ({100 * r.fraction_low:.0f}, {100 * r.fraction_high:.0f})"
                extra = ""
                if r.configuration == "P":
                    extra = f"; published {ci(r.encoder_minus_published_stored, r.encoder_minus_published_stored_low, r.encoder_minus_published_stored_high)}"
                s = "__sensitivity_unmasked_totals"
                out.append(f"| {r.cohort} | {r.configuration} | {NAME[r.encoder]} | {ci(r.encoder_minus_unmasked, r.encoder_minus_unmasked_low, r.encoder_minus_unmasked_high)}{extra} | "
                           f"{ci(r.masked_minus_unmasked, r.masked_minus_unmasked_low, r.masked_minus_unmasked_high)} | "
                           f"{ci(r.encoder_minus_masked, r.encoder_minus_masked_low, r.encoder_minus_masked_high)} | {frac} | {r.reading} | "
                           f"{ci(r['encoder_minus_masked' + s], r['encoder_minus_masked_low' + s], r['encoder_minus_masked_high' + s])}, {r['reading' + s]} |")
    out.append("\n## Fits\n")
    g = inv.groupby(["cohort", "mask", "library_size", "configuration", "role"]).agg(fits=("converged", "size"), converged=("converged", "sum"),
        median_iterations=("iterations", "median"), max_iterations=("iterations", "max"), fit_seconds=("seconds", "sum"),
        mean_masked_count_share=("mean_masked_count_share", "mean")).reset_index()
    out.append("| " + " | ".join(g.columns) + " |\n|" + "---|" * len(g.columns))
    for _, r in g.iterrows():
        out.append("| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in r) + " |")
    (c.RESULTS / "SUMMARY_TABLES.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
