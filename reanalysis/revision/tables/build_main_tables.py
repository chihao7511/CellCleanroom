"""Main Tables 1 and 2 (Markdown + TSV). Every count is read from a result file; years are parsed from the
manuscript reference list or from the Crossref lookup table made for Figure 2G."""
import json
import re

import numpy as np
import pandas as pd

from common import DER, L, L0, LOGS, OUT, rel, tsv

MAN = L0 / "fig38_retained_v1/source_data/3j_8g_manifest_coverage.csv"
OCC = L0 / "fig38_retained_v1/source_data/3b_i_recorded_occupancy.csv"
OVL = L0 / "group_overlap_v1/run01/per_task.csv"
REFS = L / "manuscript_v2/sections/08_references.md"
RX = L0 / "reference_extension_v1"
IND = L0 / "indonesia_reference_transfer_adapter_v5/fit01/summary.json"
AZI = L0 / "indonesia_reference_mapping_map_actual_review_v3/SCORE_REPLAY.json"
B2 = L / "B2_lung_reference_transfer/results"
C2S = L / "C2_perturbation/data/SOURCES.json"
C2C = L / "C2_perturbation/results/coverage.tsv"
XREF = DER / "fig2G_lung_reference_article_dates_crossref.tsv"

TASKS = [  # result key, task name, source atlas, reference key, what a held-out group is (wording carried over from the earlier Table 3)
    ("b_cell", "B cell", "Cross-tissue immune atlas", "dominguezconde2022", "Anatomical tissue"),
    ("myeloid", "Myeloid", "Cross-tissue immune atlas", "dominguezconde2022", "Anatomical tissue"),
    ("t_innate", "T and innate lymphoid cell", "Cross-tissue immune atlas", "dominguezconde2022", "Anatomical tissue"),
    ("gse84133_pancreas_donor_buffer", "Pancreas", "Pancreas islets, GSE84133", "baron2016pancreas", "Donor (group and donor fields coincide)"),
    ("plasma_b_gi_secondary_control", "Plasma and B cell", "Gastrointestinal atlas", "nowickiosuch2023gi", "Gastrointestinal site"),
    ("tabula_sapiens_skin", "Skin", "Tabula Sapiens", "tabulasapiens2022", "Recorded tissue label (includes buccal mucosa)"),
    ("tabula_sapiens_endothelium_warning", "Endothelium", "Tabula Sapiens", "tabulasapiens2022", "Source tissue value (finer than organ)"),
]


def year_of(key: str) -> int:
    line = [l for l in REFS.read_text().splitlines() if l.startswith(f"| {key} |")]
    assert len(line) == 1, key
    ys = re.findall(r"[.\]] ((?:19|20)\d{2})[;.]", line[0])
    assert len(ys) == 1, (key, ys)
    return int(ys[0])


def n(x) -> str:
    return f"{int(x):,}"


def table1():
    rows, src = [], []
    man = pd.read_csv(MAN).set_index("task")
    for k, name, atlas, ref, _ in TASKS:
        r = man.loc[k]
        assert r["scope"] == "retained"
        rows.append(("Annotation tasks", f"{name} task", atlas, str(year_of(ref)), n(r.recorded_ids), n(r.cells), n(r["labels"]),
                     "Random, donor and group holdout; meaning of the held-out group; majority-class baseline; choice of metric"))
    # matched cohorts
    cs = tsv(DER / "cohort_sizes.tsv").set_index("cohort")
    lv = tsv(DER / "label_level_counts.tsv").sort_values(["cohort", "order_coarse_to_fine"])
    coh = {"blood": ("Blood cohort", "Human Immune Health Atlas", str(year_of("gong2025hiha"))),
           "skin": ("Skin cohort", "Atopic dermatitis skin atlas", str(year_of("fiskin2026skinatlas"))),
           "lung": ("Lung cohort", "Human Lung Cell Atlas, study Banovich_Kropski_2020",
                    f"{year_of('sikkema2023hlca')} (atlas), {year_of('habermann2020fibrosis')} (study)")}
    shared = "Four encoders and expression baselines on identical cells: annotation, training size, factorial experiment, classifier, batch integration"
    for c in ("blood", "skin", "lung"):
        labs = " / ".join(n(v) for v in lv[lv.cohort == c].n_labels)
        rows.append(("Matched cohorts", coh[c][0], coh[c][1], coh[c][2], n(cs.loc[c, "donors"]), n(cs.loc[c, "cells"]), labs,
                     shared + ("; also the query of the encoder reference experiment (Tables S6j–S6l)" if c == "lung" else "")))
    # blood reference experiment
    scored, pools, qd, nl = [], set(), set(), []
    for scope in ("exact", "coarse"):
        s = json.load(open(RX / "results" / f"{scope}_native_12000" / "summary.json"))
        a = s["arms"]["aida_v2"]
        scored.append(a["cells"]); pools.add(s["query_pool"]); qd.add(a["donors"]); nl.append(len(a["labels"]))
    ind = json.load(open(IND))
    scored.append(ind["eligible_query_cells"]); pools.add(ind["query_pool"]); qd.add(ind["arms"]["aida_v2"]["donors"]); nl.append(len(ind["labels"]))
    assert len(pools) == 1 and len(qd) == 1
    rows.append(("Blood reference experiment", "Query", "Human Immune Health Atlas", str(year_of("gong2025hiha")), n(qd.pop()),
                 f"{n(pools.pop())} drawn; {' / '.join(n(v) for v in scored)} scored", " / ".join(n(v) for v in nl),
                 "Fixed query for two and three references"))
    for ref, nm, key in (("aida_v2", "AIDA v2 reference", "kock2025aida"), ("onek1k", "OneK1K reference", "yazar2022onek1k")):
        sizes, donors = [], set()
        for size in (3000, 6000, 12000):
            p = pd.read_csv(RX / "panels" / f"exact_native_{ref}_{size}.csv.gz", usecols=["donor_id"])
            sizes.append(len(p)); donors.add(p.donor_id.nunique())
        assert len(donors) == 1
        rows.append(("Blood reference experiment", nm, {"aida_v2": "Asian Immune Diversity Atlas, data freeze v2", "onek1k": "OneK1K"}[ref],
                     str(year_of(key)), n(donors.pop()), " / ".join(n(v) for v in sizes) + " per panel", " / ".join(n(v) for v in nl),
                     "Training reference; original and matched label composition"))
    az = json.load(open(AZI))
    rows.append(("Blood reference experiment", "Indonesian reference", "Indonesian blood collection", f"{year_of('fachrul2026indonesia')} (preprint)",
                 n(az["donors"]), n(az["rows"]), n(len(ind["labels"])), "Third training reference; labels checked against Azimuth"))
    # lung reference experiment
    pl = tsv(B2 / "population_ledger.tsv").set_index("study")
    xr = tsv(XREF)
    xr = xr[xr["type"] == "journal-article"].set_index("study")
    pc = tsv(B2 / "robustness_A1/A1_panel_label_counts.tsv")
    pc = pc[(pc.analysis == "primary_replication") & (pc.composition == "native")].set_index("reference")
    m = tsv(B2 / "scores/metrics_long.tsv")
    nl8 = m[(m.label_set == "L8") & (m.metric == "per_label_recall")].label.nunique()
    nl11 = m[(m.label_set == "L11") & (m.metric == "per_label_recall")].label.nunique()
    q = pl[pl.role == "query"].iloc[0]
    rows.append(("Lung reference experiment", "Query", f"Human Lung Cell Atlas, study {q.name}", str(pd.to_datetime(xr.loc[q.name, "issued"]).year),
                 n(q.eligible_donors), f"{n(q.cells_in_L8)} / {n(q.cells_in_L11)} scored", f"{nl8} / {nl11}", "Fixed query for five references"))
    for st in pl[pl.role == "primary_reference"].index:
        yr = str(pd.to_datetime(xr.loc[st, "issued"]).year) if st in xr.index else "unpublished (released with the atlas)"
        rows.append(("Lung reference experiment", "Reference", f"Human Lung Cell Atlas, study {st}", yr,
                     f"{n(pc.loc[st, 'donors'])} of {n(pl.loc[st, 'eligible_donors'])}", f"{n(pc.loc[st, 'cells'])} per panel", f"{nl8} / {nl11}",
                     "Training reference; " + {"manual": "curated labels", "transferred": "labels transferred from the atlas core"}[pl.loc[st, "label_origin"]]))
    # perturbation screens
    so = json.load(open(C2S))["datasets"]
    cov = tsv(C2C)
    pert = {"replogle_k562_essential": ("K562 screen", "Genome-scale Perturb-seq, essential genes, K562", "replogle2022perturbseq", "Perturbation prediction within and across cell lines"),
            "replogle_rpe1_essential": ("RPE1 screen", "Genome-scale Perturb-seq, essential genes, RPE1", "replogle2022perturbseq", "Perturbation prediction within and across cell lines"),
            "norman": ("K562 activation screen", "CRISPR activation screen with double perturbations, K562", "norman2019manifolds", "Perturbation prediction, secondary dataset")}
    for k, (nm, atlas, key, role) in pert.items():
        rows.append(("Perturbation screens", nm, atlas, str(year_of(key)), "cell line", n(so[k]["n_cells"]),
                     f"{n(so[k]['n_conditions_incl_ctrl'] - 1)} perturbation conditions", role))
    cols = ["Part of the study", "Dataset", "Source atlas or study", "Year of publication", "Donors [n]", "Cells used [n]",
            "Labels [n] (coarse to fine) or conditions", "Role in this study"]
    df = pd.DataFrame(rows, columns=cols)
    notes = [
        "Counts refer to the cells used in this study, not to the full deposits. Matched cohorts: labels at the coarse, (intermediate) and fine level. "
        "Blood query: cells scored with 11 exact labels, 6 lineages and 5 lineages. Lung query: cells scored with 8 and 11 labels. "
        "Reference panels: cells per training panel; lung references used six of the eligible donors of each study. "
        "Two further small lung references (three donors each) were used only in a sensitivity analysis (Table S6). "
        "The training-record status of each dataset is given in Table 2 and Table S1c; the held-out groups of the seven annotation tasks in Table 3. "
        "The role is stated once for consecutive rows that share it.",
    ]
    sources = [
        "Original tasks: " + rel(MAN) + " (cells, donor identifiers, labels).",
        "Matched cohorts: " + rel(DER / "cohort_sizes.tsv") + "; " + rel(DER / "label_level_counts.tsv") + ".",
        "Blood reference experiment: " + rel(RX / "results") + "/{exact,coarse}_native_12000/summary.json; " + rel(RX / "panels") +
        "/exact_native_<reference>_<size>.csv.gz; " + rel(IND) + "; " + rel(AZI) + " (cells and donors of the Indonesian reference).",
        "Lung reference experiment: " + rel(B2 / "population_ledger.tsv") + "; " + rel(B2 / "robustness_A1/A1_panel_label_counts.tsv") + "; " +
        rel(B2 / "scores/metrics_long.tsv") + ".",
        "Perturbation screens: " + rel(C2S) + " (cells; conditions without control).",
        "Year of publication: parsed from " + rel(REFS) + " (manuscript reference list); lung atlas studies from " + rel(XREF) +
        " (Crossref 'issued' date of the journal article). Schiller_2021 has no source article assigned in the reference screen.",
        "Dataset names, source names and the role column are descriptive text written in scripts/build_main_tables.py.",
    ]
    return df, notes, sources


def short_remark(r: str) -> str:
    """Short form of a remark of status_table.build() for main Table 2 (Table S1c keeps the full remark).
    Counts in the remark are carried over from the full remark, which reads them from the result files."""
    if not r:
        return ""
    m = re.fullmatch(r"listed at study level: (\d+) of (\d+) dataset objects used here carry a listed identifier", r)
    if m:
        return f"{m.group(1)} of {m.group(2)} objects used here listed (study-level listing)"
    fixed = {
        "source article cited in the inventory": "source article cited",
        "source article not cited; public before the inventory cutoff": "source article not cited",
        "source article not cited; public before the inventory cutoff; first public as a preprint shortly before the cutoff, journal article after it":
            "not cited; preprint before the cutoff, journal article after",
        "unpublished study released with the atlas; no article to match": "unpublished study; no article to match",
        "study listed through one dataset object; the object used by the annotation task was not identified, so the share refers to the study":
            "study listed via one object; object used unidentified; share is study-level",
    }
    if r in fixed:
        return fixed[r]
    if r.startswith("the object used here was deposited after the inventory and is not listed; an earlier object of the same study is listed"):
        return "v2 object used here not listed; share of the earlier object"
    raise ValueError(f"no short form for remark: {r}")


def table_status():
    import status_table as st
    d = st.build()
    rows = []
    for ds, g in d.groupby("dataset", sort=False):
        g = g.set_index("model")
        sr = {m: short_remark(g.loc[m, "remark"]) for m in st.MODELS}
        parts = []
        if sr["UCE33L"] and sr["UCE33L"] == sr["scCello"]:      # identical remarks for UCE and scCello are merged
            parts.append("UCE, scCello: " + sr["UCE33L"])
        else:
            parts += [f"{nm}: {sr[m]}" for m, nm in (("UCE33L", "UCE"), ("scCello", "scCello")) if sr[m]]
        if sr["GeneformerV1"]:
            parts.append("Geneformer: " + sr["GeneformerV1"])
        rem = "; ".join(parts)
        assert len(rem.split()) <= 14, rem
        rows.append({"Dataset": ds, "Use in this study": g.part.iloc[0],
                     "UCE: status": g.loc["UCE33L", "status"], "UCE: primary cells in corpus [%]": st.share_text(g.loc["UCE33L"]),
                     "scCello: status": g.loc["scCello", "status"], "scCello: primary cells in corpus [%]": st.share_text(g.loc["scCello"]),
                     "Geneformer: status": g.loc["GeneformerV1", "status"], "Remark": rem})
    df = pd.DataFrame(rows)
    lc = json.load(open(L / "A_provenance_validation/results/label_counts.json"))
    notes = [
        f"Status in the documented training inventory of each model (UCE 33-layer, {lc['disclosure_records']['UCE33L']} rows; scCello, "
        f"{lc['disclosure_records']['scCello']} dataset identifiers; Geneformer V1-10M, {lc['geneformer_citations_total']} cited sources): listed; earlier version of the same data listed; not listed, public before the inventory; released after the inventory; "
        "not assessed (unpublished study, no citation to match). 'Listed as part of the full atlas object' means that the atlas object holding the study is listed. "
        "AIDA v2: the cells of the earlier, listed object were later registered as copies, consistent with the v2 object holding them (not verified cell by cell). "
        "Full remarks in Table S1c.",
        "Primary cells in corpus, one definition for every row: cells of the study in the documented corpus divided by the rows of the study flagged as "
        "primary data in the CELLxGENE Census release of 2023-07-25 (the release behind the scCello corpus and the nearest hosted release to the one named "
        "by UCE). Both corpora kept primary rows only. 'Bounds': the corpus does not separate the studies of the lung atlas object, so only arithmetic bounds "
        "exist. 'No primary cells in the snapshot': every row of the study was flagged as a copy, so none was eligible. 'Not in the snapshot': the object "
        "was deposited later. 'Not quantifiable': no deposit joins to the inventory. For Geneformer the share is not quantifiable for any dataset, "
        "because its inventory gives citations without cell counts or deposit identifiers.",
        "Status and share describe documented membership at study or object level. Whether an individual evaluated cell was used to train a checkpoint "
        "cannot be determined for any model. Lung atlas studies are assigned to their source articles as in Supplementary Table 1 of the atlas "
        "publication (Sikkema et al., 2023); Schiller_2021 is listed there as unpublished.",
    ]
    return df, notes, ["Built by scripts/status_table.py from: " + "; ".join(st.SRC) + "."]


def table2():
    man = pd.read_csv(MAN).set_index("task")
    ovl = pd.read_csv(OVL).set_index("task")
    occ = pd.read_csv(OCC)
    g = occ[occ.n > 0].groupby(["task", "source_id"]).group.nunique()
    rows = []
    for k, name, atlas, _, what in TASKS:
        m, o = man.loc[k], ovl.loc[k]
        assert int(m.nominal_groups) == int(o.recorded_groups)
        d_all = int(g.loc[k].shape[0])
        assert d_all == int(m.recorded_ids)
        d_x = int((g.loc[k] > 1).sum())
        share = 100 * o.scored_with_training_donor_id / o.scored_cells
        assert abs(share - o.pct_scored_with_training_donor_id) < 1e-3
        rows.append(dict(task=f"{name}", atlas=atlas, what=what, groups=int(m.nominal_groups), donors=d_all, crossed=d_x,
                         folds=int(o.retained_group_folds), scored=int(o.scored_cells), shared=int(o.scored_with_training_donor_id), share=share))
    d = pd.DataFrame(rows)
    assert d.folds.sum() == 40
    md = pd.DataFrame({
        "Task": d.task, "Source atlas": d.atlas, "Grouping variable (what a held-out group is)": d.what, "Groups [n]": d.groups.map(n),
        "Donors [n]": d.donors.map(n), "Donors present in more than one group [n]": d.crossed.map(n),
        "Retained group folds [n]": d.folds.map(n), "Scored cells in the retained folds [n]": d.scored.map(n),
        "Scored cells from donors that also contribute training cells [n (%)]": [f"{n(a)} ({b:.1f})" for a, b in zip(d.shared, d.share)],
    })
    tv = pd.DataFrame({
        "Task": d.task, "Source atlas": d.atlas, "Grouping variable (what a held-out group is)": d.what, "Groups [n]": d.groups, "Donors [n]": d.donors,
        "Donors present in more than one group [n]": d.crossed, "Retained group folds [n]": d.folds,
        "Scored cells in the retained folds [n]": d.scored, "Scored cells from donors that also contribute training cells [n]": d.shared,
        "Scored cells from donors that also contribute training cells [%]": d.share.round(2),
    })
    notes = [
        "Group holdout withholds all cells that share one value of the grouping variable. A group fold was retained when it met the size criteria of "
        "the group-holdout analysis (40 folds in the seven tasks). Scored cells: held-out cells whose label occurred in training.",
        "Where all scored cells come from donors who also contribute training cells, group holdout tests a new group in familiar donors; where none "
        "do (pancreas), it tests new donors.",
    ]
    sources = [
        rel(OVL) + " (retained folds, scored cells, cells from donors with training cells).",
        rel(MAN) + " (groups, donor identifiers).",
        rel(OCC) + " (donor by group occupancy; donors present in more than one group are counted by the script).",
        "The wording of the grouping variable is carried over from the earlier Table 3 (manuscript_v2/sections/02_results_2.2_holdout_units.md); "
        "it is descriptive text, no result file holds it.",
    ]
    return md, tv, notes, sources


def write_md(path, title, df, notes, sources):
    lines = [f"**{title}**", "", "| " + " | ".join(df.columns) + " |", "|" + "|".join("---" for _ in df.columns) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(v) for v in r) + " |")
    lines += [""] + notes + ["", "<!-- Sources (every number is read by scripts/build_main_tables.py):"] + ["     - " + s for s in sources] + ["-->", ""]
    path.write_text("\n".join(lines))


PART, ROLE = "Part of the study", "Role in this study"


def _shared(g: pd.DataFrame):
    """Role shared by every row of a part: the first row's role when every role of the part starts with it, else None."""
    first = g[ROLE].iloc[0]
    return first if g[ROLE].map(lambda r: r == first or r.startswith(first + "; ")).all() else None


def _addition(role: str, shared: str) -> str:
    """What a row adds to the shared role of its part ('' if nothing)."""
    rest = role[len(shared):].lstrip("; ")
    return rest[:1].upper() + rest[1:]


def role_once(df: pd.DataFrame) -> pd.Series:
    """Role column with the text kept only on the first row of each run of identical roles within a part; in a part whose rows
    share one role, the first row carries it and a row that adds to it shows only the addition."""
    out = []
    for _, g in df.groupby(PART, sort=False):
        sh = _shared(g)
        if sh is not None:
            out.append(pd.Series([sh] + [_addition(r, sh) for r in g[ROLE].iloc[1:]], index=g.index))
        else:
            prev = g[ROLE].shift()
            out.append(g[ROLE].where(g[ROLE] != prev, ""))
    return pd.concat(out).loc[df.index]


def write_md_grouped(path, title, df, notes, sources):
    """Table 1 as Markdown: one heading row per part of the study (bold, in the first column); a role shared by every
    row of the part is written on the heading row (a row that adds to it shows only the addition), otherwise once per run of identical roles."""
    cols = [c for c in df.columns if c != PART]
    lines = [f"**{title}**", "", "| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for part, g in df.groupby(PART, sort=False):
        sh = _shared(g)
        head = [f"**{part}**"] + [""] * (len(cols) - 2) + [sh or ""]
        lines.append("| " + " | ".join(head) + " |")
        roles = g[ROLE].map(lambda r: _addition(r, sh)) if sh is not None else role_once(g)
        for i, r in g.iterrows():
            lines.append("| " + " | ".join(str(roles[i]) if c == ROLE else str(r[c]) for c in cols) + " |")
    lines += [""] + notes + ["", "<!-- Sources (every number is read by scripts/build_main_tables.py):"] + ["     - " + s for s in sources] + ["-->", ""]
    path.write_text("\n".join(lines))


def main():
    t1, n1, s1 = table1()
    assert list(t1.columns[[0, -1]]) == [PART, ROLE]
    assert (t1[PART] != t1[PART].shift()).sum() == t1[PART].nunique()   # every part is one contiguous block
    write_md_grouped(OUT / "Table1.md", "Table 1. Data used in this study.", t1, n1, s1)
    t1v = t1.assign(**{ROLE: role_once(t1)})
    t1v.apply(lambda c: c.str.replace(",", "", regex=False) if c.name in ("Donors [n]", "Cells used [n]", "Labels [n] (coarse to fine) or conditions") else c
              ).to_csv(OUT / "Table1.tsv", sep="\t", index=False)
    ts, ns, ss = table_status()
    write_md(OUT / "Table2.md", "Table 2. Training-record status of every dataset evaluated in this study.", ts, ns, ss)
    ts.to_csv(OUT / "Table2.tsv", sep="\t", index=False)
    md2, tv2, n2, s2 = table2()
    write_md(OUT / "Table3.md", "Table 3. The held-out group in each of the seven annotation tasks.", md2, n2, s2)
    tv2.to_csv(OUT / "Table3.tsv", sep="\t", index=False)
    (LOGS / "main_tables.json").write_text(json.dumps([
        dict(sheet="Table1", title="Data used in this study", rows=len(t1), columns=t1.shape[1], script="scripts/build_main_tables.py", sources=s1),
        dict(sheet="Table2", title="Training-record status of every dataset evaluated in this study", rows=len(ts), columns=ts.shape[1],
             script="scripts/build_main_tables.py + scripts/status_table.py", sources=ss),
        dict(sheet="Table3", title="The held-out group in each of the seven annotation tasks", rows=len(md2), columns=md2.shape[1],
             script="scripts/build_main_tables.py", sources=s2)], indent=1))
    print(ts.to_string())


if __name__ == "__main__":
    main()
