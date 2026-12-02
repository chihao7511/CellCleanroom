"""Training-record status of every dataset evaluated in the paper, for the three inventories.

One definition of the cell share for every row:
  share = cells of the study in the documented corpus / rows of the study flagged as primary data in the
          CELLxGENE Census release of 2023-07-25 (F_cell_level_coverage: column f_prim for a study family;
          bounds from hlca_study_breakdown.tsv for a study inside the lung atlas object).
Used by build_main_tables.py (main Table 2) and build_S1.py (Table S1c).
"""
import numpy as np
import pandas as pd

from common import DER, L, rel, tsv

A = L / "A_provenance_validation/results"
F = L / "F_cell_level_coverage/results"
SRC = [rel(A / "cohort_status.tsv"), rel(F / "cohort_coverage.tsv"), rel(F / "hlca_study_breakdown.tsv"),
       rel(DER / "fig2G_status_matrix_final.tsv") + " (lung atlas studies: status in the Geneformer citation list, from "
       "A_provenance_validation/results/geneformer_citation_truth.tsv and figures_v1/derived/fig2G_lung_reference_article_dates_crossref.tsv)"]
MODELS = ["UCE33L", "scCello", "GeneformerV1"]
MNAME = {"UCE33L": "UCE 33-layer", "scCello": "scCello", "GeneformerV1": "Geneformer V1-10M", "UCE": "UCE 33-layer", "Geneformer": "Geneformer V1-10M"}
# cohort key in the result files -> (part of the study, display name)
COH = {
    "HIHA (Human Immune Health Atlas)": ("Matched cohort (blood); query of the blood reference experiment", "Human Immune Health Atlas"),
    "Atopic Dermatitis Atlas": ("Matched cohort (skin)", "Atopic dermatitis skin atlas"),
    "OneK1K": ("Blood reference", "OneK1K"),
    "AIDA v2 (Asian Immune Diversity Atlas, data freeze v2)": ("Blood reference", "Asian Immune Diversity Atlas, data freeze v2"),
    "Indonesia PBMC": ("Blood reference", "Indonesian blood collection"),
    "Cross-tissue immune atlas (Dominguez Conde 2022)": ("Annotation tasks (B cell, myeloid, T and innate lymphoid cell)", "Cross-tissue immune atlas"),
    "Tabula Sapiens": ("Annotation tasks (skin, endothelium)", "Tabula Sapiens"),
    "GI (Nowicki-Osuch 2023)": ("Annotation task (plasma and B cell)", "Gastrointestinal atlas"),
    "Pancreas GSE84133 (Baron 2016)": ("Annotation task (pancreas)", "Pancreas islets, GSE84133"),
}
LUNG = [("Lung atlas, Banovich_Kropski_2020", "Banovich_Kropski_2020", "Matched cohort (lung); query of the lung reference experiment"),
        ("Misharin_Budinger_2018", "Misharin_Budinger_2018", "Lung reference"), ("Lafyatis_Rojas_2019", "Lafyatis_Rojas_2019", "Lung reference"),
        ("Teichmann_Meyer_2019", "Teichmann_Meyer_2019", "Lung reference"), ("Meyer_2021", "Meyer_2021", "Lung reference"),
        ("Schiller_2021", "Schiller_2021", "Lung reference")]
ORDER = ["Human Immune Health Atlas", "Atopic dermatitis skin atlas", "Human Lung Cell Atlas, study Banovich_Kropski_2020", "OneK1K",
         "Asian Immune Diversity Atlas, data freeze v2", "Indonesian blood collection"] + [f"Human Lung Cell Atlas, study {s}" for _, s, _ in LUNG[1:]] + [
         "Cross-tissue immune atlas", "Tabula Sapiens", "Gastrointestinal atlas", "Pancreas islets, GSE84133"]
S_LISTED, S_EARLIER, S_BEFORE, S_AFTER, S_NA = ("listed", "earlier version of the same data listed", "not listed, public before the inventory",
                                                "released after the inventory", "not assessed")


def build() -> pd.DataFrame:
    cs = tsv(A / "cohort_status.tsv")
    cov = tsv(F / "cohort_coverage.tsv")
    fam = cov[cov.level == "study_family"].set_index(["cohort", "model"])
    rows = []
    for key, (part, name) in COH.items():
        for m in MODELS:
            r = cs[(cs.cohort == key) & (cs.model == m)].iloc[0]
            det = str(r.status_detail)
            remark = ""
            if r.status == "LISTED":
                status = S_LISTED
                if r.n_used_objects > 1:
                    remark = f"listed at study level: {int(r.n_used_objects_listed)} of {int(r.n_used_objects)} dataset objects used here carry a listed identifier"
            elif r.status == "POST-CUTOFF":
                status = S_AFTER
            elif r.status == "UNLISTED-AMBIGUOUS" and "earlier object of the same study is LISTED" in det:
                status = S_EARLIER
                remark = ("the object used here was deposited after the inventory and is not listed; an earlier object of the same study is listed, "
                          "and the share refers to that object (its cells were later registered as copies, consistent with the later object holding them; "
                          "not verified cell by cell)")
            elif r.status == "UNLISTED-AMBIGUOUS" and det.startswith("study LISTED via object"):
                status = S_LISTED
                remark = "study listed through one dataset object; the object used by the annotation task was not identified, so the share refers to the study"
            elif r.status == "UNLISTED-AMBIGUOUS":
                status = S_BEFORE
            else:
                raise ValueError((key, m, r.status))
            lo = hi = ncorp = nprim = nrows = np.nan
            if m == "GeneformerV1":
                share = "not quantifiable (inventory has no cell counts or deposit identifiers)"
            elif (key, m) in fam.index and bool(fam.loc[(key, m), "listed"] in (True, "True")) and pd.notna(fam.loc[(key, m), "f_prim"]):
                f = fam.loc[(key, m)]
                lo = hi = 100 * float(f.f_prim)
                ncorp, nprim, nrows = float(f.n_corpus), float(f.N_prim_release), float(f.denominator_release)
                assert abs(ncorp / nprim - float(f.f_prim)) < 1e-9
                share = "value"
            elif status == S_AFTER:
                share = "not in the snapshot (deposited later)"
            else:
                share = "not quantifiable (no deposit that joins to the inventory)"
            rows.append(dict(part=part, dataset=name, model=m, status=status, share_state=share, share_lo=lo, share_hi=hi, corpus_lo=ncorp, corpus_hi=ncorp,
                             primary_rows=nprim, all_rows=nrows, remark=remark))
    # ---- studies inside the lung atlas object
    g = tsv(DER / "fig2G_status_matrix_final.tsv")
    h = tsv(F / "hlca_study_breakdown.tsv").set_index("study")
    for grow, study, part in LUNG:
        for m_short, m in (("UCE", "UCE33L"), ("scCello", "scCello"), ("Geneformer", "GeneformerV1")):
            r = g[(g.row == grow) & (g.model == m_short)].iloc[0]
            lo = hi = clo = chi = nprim = nrows = np.nan
            remark = ""
            if m == "GeneformerV1":
                status = {"listed": S_LISTED, "not listed": S_BEFORE, "not assessed": S_NA}[r.status]
                share = "not quantifiable (inventory has no cell counts or deposit identifiers)"
                remark = {S_LISTED: "source article cited in the inventory", S_BEFORE: "source article not cited; public before the inventory cutoff",
                          S_NA: "unpublished study released with the atlas; no article to match"}[status]
                if isinstance(r.note, str) and "preprint" in r.note:
                    remark += "; first public as a preprint shortly before the cutoff, journal article after it"
            else:
                assert r.status == "listed"
                status = "listed as part of the full atlas object"
                hh = h.loc[study]
                nprim, nrows = float(hh.primary_release), float(hh.rows_release)
                pre = "UCE" if m == "UCE33L" else "scCello"
                clo, chi = float(hh[f"{pre}_lower_bound_cells"]), float(hh[f"{pre}_upper_bound_cells"])
                if nprim == 0:
                    share = "no primary cells in the snapshot (none eligible for the corpus)"
                    assert clo == 0 and chi == 0
                else:
                    lo, hi = 100 * clo / nprim, 100 * chi / nprim
                    share = "bounds only (the corpus has no field that separates the studies of the atlas object)"
            rows.append(dict(part=part, dataset=f"Human Lung Cell Atlas, study {study}", model=m, status=status, share_state=share, share_lo=lo,
                             share_hi=hi, corpus_lo=clo, corpus_hi=chi, primary_rows=nprim, all_rows=nrows, remark=remark))
    d = pd.DataFrame(rows)
    d["__o"] = d.dataset.map({v: i for i, v in enumerate(ORDER)})
    assert d["__o"].notna().all()
    d["__m"] = d.model.map({m: i for i, m in enumerate(MODELS)})
    return d.sort_values(["__o", "__m"]).drop(columns=["__o", "__m"]).reset_index(drop=True)


def share_text(r) -> str:
    """Compact text of the primary-cell share for the main table."""
    if r.share_state == "value":
        return f"{r.share_lo:.1f}"
    if r.share_state.startswith("bounds only"):
        return f"{r.share_lo:.1f}–{r.share_hi:.1f} (bounds)"
    if r.share_state.startswith("no primary cells"):
        return "no primary cells in the snapshot"
    if r.share_state.startswith("not in the snapshot"):
        return "not in the snapshot"
    return "not quantifiable"


if __name__ == "__main__":
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 60); pd.set_option("display.max_rows", 100)
    d = build()
    print(d.drop(columns=["remark", "part"]).to_string())
