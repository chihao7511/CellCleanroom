#!/usr/bin/env python
"""Workstream B: metadata-only reference-feasibility screen (obs counts only; no expression, no models).

Usage: python -I 04_screen.py <config.json> <outdir>

Config keys
  name, obs_parquet, study_col, donor_col, sample_col
  label_cols: list of obs columns with harmonized labels
  null_labels: label values treated as "not annotated at this level" and dropped
  populations: {pop_name: pandas-query string}   (eligible populations, all pre-stated)
Gates (pre-stated, identical for every atlas / population / label level; nothing is chosen by an outcome):
  study-level:   >= D eligible donors (D in 4, 6, 10 = pre-stated gates)  AND  >= 3000 eligible cells
                 D = 2 and D = 3 are additionally tabulated as SUB-THRESHOLD descriptive rows (column gate_status); they were added
                 after the pre-stated gates had been tabulated, on metadata counts only (no model output exists in this workstream).
  label support: a label is "supported" in a study if it has >= 50 eligible cells coming from >= 3 donors
                 variant S1: donors counted if >= 1 cell of the label; variant S2 (stricter): donors counted if >= 10 cells
  a study qualifies if it passes the study-level gate and has >= 8 supported labels
  shared label set = intersection of supported labels over all qualifying studies
  fixed query candidate = qualifying study with most eligible donors (ties: more cells); the rest are references
  design is called feasible if #references >= 5 and #shared labels >= 8
Upper bound: over ALL 6-study subsets of the qualifying studies (1 query + 5 references), the largest shared-label count
  (best_6subset_*). If this is < 8, no choice of studies can make the design feasible under that gate.
Additional descriptive output: greedy drop path (drop the study whose removal enlarges the shared set most, while >=6 studies remain).
"""
import sys, json, os, itertools
import pandas as pd, numpy as np

cfg = json.load(open(sys.argv[1])); outdir = sys.argv[2]
os.makedirs(outdir, exist_ok=True)
obs = pd.read_parquet(cfg["obs_parquet"])
S, D, SM = cfg["study_col"], cfg["donor_col"], cfg.get("sample_col")
NULL = set(cfg.get("null_labels", ["None", "nan", "NaN", "", "unknown", "Unknown"]))
MIN_CELLS, MIN_LABELS, LAB_CELLS, LAB_DONORS = 3000, 8, 50, 3
DONOR_GATES = [2, 3, 4, 6, 10]
PRESTATED = {4, 6, 10}
for c in [S, D] + cfg["label_cols"]:
    obs[c] = obs[c].astype(str)

summary_rows, gate_rows = [], []
tot = obs.groupby(S).agg(cells_all=(D, "size"), donors_all=(D, "nunique"))
tot.to_csv(os.path.join(outdir, "study_totals_unfiltered.tsv"), sep="\t")

for pop, q in cfg["populations"].items():
    e = obs.query(q, engine="python") if q else obs
    pdir = os.path.join(outdir, pop); os.makedirs(pdir, exist_ok=True)
    per_donor = e.groupby([S, D]).size().rename("cells").reset_index()
    per_donor.to_csv(os.path.join(pdir, "study_donor_cells.tsv"), sep="\t", index=False)
    ss = e.groupby(S).agg(eligible_cells=(D, "size"), eligible_donors=(D, "nunique"))
    ss["eligible_donors_ge200cells"] = per_donor[per_donor.cells >= 200].groupby(S).size().reindex(ss.index).fillna(0).astype(int)
    if SM: ss["eligible_samples"] = e.groupby(S)[SM].nunique()
    for extra in cfg.get("describe_cols", []):
        ss[extra] = e.groupby(S)[extra].agg(lambda x: "; ".join("%s=%d" % (k, v) for k, v in x.astype(str).value_counts().items() if v > 0))
    ss = tot.join(ss, how="left").fillna({"eligible_cells": 0, "eligible_donors": 0})
    ss.to_csv(os.path.join(pdir, "study_summary.tsv"), sep="\t")
    # donors shared between studies
    dn = e.groupby(D)[S].nunique()
    shared_d = dn[dn > 1]
    with open(os.path.join(pdir, "donor_overlap_between_studies.txt"), "w") as fh:
        fh.write("eligible donors: %d; donor IDs occurring in >1 study: %d\n" % (len(dn), len(shared_d)))
        if len(shared_d):
            x = e[e[D].isin(shared_d.index)].groupby([D, S]).size().rename("cells").reset_index()
            fh.write(x.to_string(index=False) + "\n")
    for lab in cfg["label_cols"]:
        el = e[~e[lab].isin(NULL)]
        cells = pd.crosstab(el[S], el[lab])
        dl = el.groupby([S, lab, D]).size().rename("n").reset_index()
        don1 = dl.groupby([S, lab]).size().unstack(fill_value=0).reindex(index=cells.index, columns=cells.columns, fill_value=0)
        don10 = dl[dl.n >= 10].groupby([S, lab]).size().unstack(fill_value=0).reindex(index=cells.index, columns=cells.columns, fill_value=0)
        cells.T.to_csv(os.path.join(pdir, "label_x_study_cells__%s.tsv" % lab), sep="\t")
        don1.T.to_csv(os.path.join(pdir, "label_x_study_donors_ge1cell__%s.tsv" % lab), sep="\t")
        don10.T.to_csv(os.path.join(pdir, "label_x_study_donors_ge10cells__%s.tsv" % lab), sep="\t")
        n_unlab = int(e[lab].isin(NULL).sum())
        for sv, don in (("S1_donors_ge1cell", don1), ("S2_donors_ge10cells", don10)):
            supp = (cells >= LAB_CELLS) & (don >= LAB_DONORS)
            supp.T.astype(int).to_csv(os.path.join(pdir, "label_x_study_supported_%s__%s.tsv" % (sv, lab)), sep="\t")
            for dg in DONOR_GATES:
                base = [s for s in ss.index if ss.loc[s, "eligible_donors"] >= dg and ss.loc[s, "eligible_cells"] >= MIN_CELLS]
                qual = [s for s in base if s in supp.index and supp.loc[s].sum() >= MIN_LABELS]
                def shared_of(studies):
                    return sorted(supp.columns[supp.loc[studies].all(axis=0)]) if studies else []
                shared = shared_of(qual)
                qsorted = sorted(qual, key=lambda s: (-ss.loc[s, "eligible_donors"], -ss.loc[s, "eligible_cells"]))
                query = qsorted[0] if qsorted else ""
                refs = [s for s in qual if s != query]
                # dominance of a single reference study within each shared label (reference cells only)
                dom = ""
                if refs and shared:
                    sub = cells.loc[refs, shared]
                    frac = (sub.max(axis=0) / sub.sum(axis=0)).sort_values(ascending=False)
                    dom = "; ".join("%s:%s=%.2f" % (l, sub[l].idxmax(), frac[l]) for l in frac.index[:5])
                # greedy drop path (query always kept)
                path, cur = [], list(qual)
                while len(cur) > 6:
                    best = max([s for s in cur if s != query], key=lambda s: (len(shared_of([x for x in cur if x != s])), -ss.loc[s, "eligible_donors"]))
                    cur = [x for x in cur if x != best]
                    path.append("drop %s -> %d studies, %d shared" % (best, len(cur), len(shared_of(cur))))
                best_n, best_sub = (len(shared), list(qual)) if len(qual) == 6 else (0, [])
                if 6 < len(qual) <= 20:
                    arr = supp.loc[qual].values
                    for comb in itertools.combinations(range(len(qual)), 6):
                        k = int(arr[list(comb)].all(axis=0).sum())
                        dsum = sum(ss.loc[qual[i], "eligible_donors"] for i in comb)
                        if (k, dsum) > (best_n, sum(ss.loc[x, "eligible_donors"] for x in best_sub) if best_sub else -1):
                            best_n, best_sub = k, [qual[i] for i in comb]
                gate_rows.append(dict(atlas=cfg["name"], population=pop, label_level=lab, n_labels_at_level=cells.shape[1], cells_unlabelled_at_level=n_unlab,
                    support_variant=sv, min_donors=dg, gate_status=("pre-stated" if dg in PRESTATED else "sub-threshold_descriptive"), min_cells=MIN_CELLS, n_pass_study_gate=len(base), n_qualifying=len(qual),
                    qualifying_studies="; ".join("%s(d=%d,c=%d,L=%d)" % (s, ss.loc[s, "eligible_donors"], ss.loc[s, "eligible_cells"], supp.loc[s].sum()) for s in qsorted),
                    n_shared_labels=len(shared), shared_labels="; ".join(shared), query_candidate=query, n_references=len(refs),
                    feasible_ge5refs_ge8labels=bool(len(refs) >= 5 and len(shared) >= MIN_LABELS),
                    query_cells_in_shared=int(cells.loc[query, shared].sum()) if query and shared else 0,
                    best_6subset_n_shared=best_n if len(qual) >= 6 else "", best_6subset_studies="; ".join(best_sub), best_6subset_shared_labels="; ".join(shared_of(best_sub)) if best_sub else "",
                    top_single_study_share_of_reference_cells=dom, greedy_drop_path=" | ".join(path)))
pd.DataFrame(gate_rows).to_csv(os.path.join(outdir, "GATES.tsv"), sep="\t", index=False)
print("done", cfg["name"], len(gate_rows), "gate rows ->", outdir)
