"""Table S1 - record-matching validation: all conditions, threshold sweep, status of every dataset."""
import re

import pandas as pd

from common import DER, L, Sheet, order_by, rel, tsv

A = L / "A_provenance_validation" / "results"
MODEL = {"UCE33L": "UCE 33-layer", "scCello": "scCello", "GeneformerV1": "Geneformer V1-10M",
         "UCE": "UCE 33-layer", "Geneformer": "Geneformer V1-10M"}
MODEL_ORDER = ["UCE 33-layer", "scCello", "Geneformer V1-10M"]
VIEW = {"PUB": "Publication record", "GEO": "GEO series record"}
DISC = {"AS_PUBLISHED": "As published", "REGISTRY_RESOLVED": "After identifier lookup in CELLxGENE",
        "CITATION_RESOLVED": "After citation lookup in Crossref"}
IDS = {"ids_available": "shown", "ids_masked": "hidden"}
KEY = ["model", "view", "disclosure_condition", "identifier_setting"]
SCRIPT = "scripts/build_S1.py"


def _labels(d):
    d = d.copy()
    d["Model inventory"] = d.model.map(MODEL)
    d["Record of the query study"] = d["view"].map(VIEW)
    d["Inventory form"] = d.disclosure_condition.map(DISC)
    d["Identifiers"] = d.identifier_setting.map(IDS)
    return d


def s1a() -> Sheet:
    m = tsv(A / "metrics_primary.tsv")
    assert m[KEY + ["operating_point", "integrative_rule"]].duplicated().sum() == 0
    pos = m[(m.integrative_rule == "primary") & (m.operating_point == "possible_or_better")]
    lik = m[(m.integrative_rule == "primary") & (m.operating_point == "likely_or_better")][KEY + ["TP"]].rename(columns={"TP": "TP_likely"})
    brd = m[(m.integrative_rule == "broad") & (m.operating_point == "possible_or_better")][KEY + ["FP", "n_negative_with_view"]].rename(
        columns={"FP": "FP_broad", "n_negative_with_view": "neg_broad"})
    d = pos.merge(lik, on=KEY, validate="1:1").merge(brd, on=KEY, validate="1:1")
    assert len(d) == 20
    # consistency: percentage recomputed from the counts equals the stored sensitivity
    assert ((d.TP / d.n_positive_with_view - d.sensitivity).abs() < 6e-5).all()
    d = _labels(d)
    out = pd.DataFrame({
        "Model inventory": d["Model inventory"], "Record of the query study": d["Record of the query study"],
        "Inventory form": d["Inventory form"], "Identifiers": d["Identifiers"],
        "Listed studies with this record [n]": d.n_positive_with_view,
        "Listed studies called [n]": d.TP,
        "Listed studies called [%]": 100 * d.TP / d.n_positive_with_view,
        "Wilson 95% interval, lower [%]": 100 * d.sens_wilson_lo, "Wilson 95% interval, upper [%]": 100 * d.sens_wilson_hi,
        "Listed studies called as 'likely' [n]": d.TP_likely,
        "Later studies with this record [n]": d.n_negative_with_view,
        "Later studies called [n]": d.FP,
        "Later studies not called, Wilson 95% lower bound [%]": 100 * d.spec_wilson_lo,
        "Later studies under the broader reuse rule [n]": d.neg_broad,
        "Later studies called under the broader reuse rule [n]": d.FP_broad,
    })
    out = order_by(out, **{"Model inventory": MODEL_ORDER, "Record of the query study": list(VIEW.values()),
                           "Inventory form": list(DISC.values()), "Identifiers": ["hidden", "shown"]})
    notes = [
        "Unit: study (CELLxGENE collections sharing a DOI are one study). Listed studies are documented in the model's training inventory; "
        "later studies were first released after the inventory cutoff and are used as negatives.",
        "Called: the unchanged matcher returned 'possible' or better (score >= 0.52) for the study; 'likely' requires a score >= 0.78.",
        "Inventory form: 'as published' uses the inventory exactly as released (UCE: titles without DOI; scCello: dataset identifiers only; "
        "Geneformer: literature citations); the lookup forms first resolve each inventory entry to its registry or Crossref record.",
        "Identifiers hidden: DOI, PMID and accession fields were removed from both records before matching.",
        "Percentage = listed studies called / listed studies with this record. Intervals are Wilson score intervals, the type drawn in Figure 2B "
        "and used for every proportion of Table S1.",
        "Broader reuse rule: a stricter keyword rule for excluding integrative or re-used collections from the later studies (fewer negatives).",
        "The percentages use the studies that could be evaluated: studies of undetermined status and unresolved Geneformer citations are excluded (Table S1d).",
    ]
    return Sheet("S1a", "Table S1a. Recognition of studies listed in three documented training inventories: every condition.", out,
                 notes=notes, sources=[rel(A / "metrics_primary.tsv")], script=SCRIPT).finalize()


def s1b() -> Sheet:
    t = tsv(A / "threshold_sweep.tsv")
    assert t[KEY + ["possible_threshold", "likely_threshold"]].duplicated().sum() == 0 and len(t) == 1240
    d = _labels(t)
    out = pd.DataFrame({
        "Model inventory": d["Model inventory"], "Record of the query study": d["Record of the query study"],
        "Inventory form": d["Inventory form"], "Identifiers": d["Identifiers"],
        "Threshold for 'possible' [score]": d.possible_threshold, "Threshold for 'likely' [score]": d.likely_threshold,
        "Original thresholds": d.is_original_setting.map({1: "yes", 0: "no"}),
        "Listed studies [n]": d.n_pos, "Later studies [n]": d.n_neg,
        "Listed studies called, possible or better [%]": 100 * d.sens_possible_or_better,
        "Later studies called, possible or better [%]": 100 * d.fpr_possible_or_better,
        "Listed studies called, likely or better [%]": 100 * d.sens_likely_or_better,
        "Later studies called, likely or better [%]": 100 * d.fpr_likely_or_better,
    })
    out = order_by(out, **{"Model inventory": MODEL_ORDER, "Record of the query study": list(VIEW.values()),
                           "Inventory form": list(DISC.values()), "Identifiers": ["hidden", "shown"],
                           "Threshold for 'possible' [score]": None, "Threshold for 'likely' [score]": None})
    fmt = {"Threshold for 'possible' [score]": "pp", "Threshold for 'likely' [score]": "pp"}
    notes = [
        "62 combinations of the two thresholds (possible 0.40-0.70, likely 0.55-0.90, possible < likely) for each of the 20 conditions of Table S1a; "
        "the default setting is 0.52 / 0.78.",
        "Percentages are shares of the listed (or later) studies that have the record in question. Definitions as in Table S1a.",
        "The decisions for the 324 record pairs of the dataset–inventory audit under the same 62 settings are in the source data of Figure 2D.",
    ]
    return Sheet("S1b", "Table S1b. Threshold sweep: studies called under 62 threshold settings.", out, fmt=fmt, notes=notes,
                 sources=[rel(A / "threshold_sweep.tsv")], script=SCRIPT).finalize()


def s1c() -> Sheet:
    import status_table as st
    d = st.build()
    out = pd.DataFrame({
        "Dataset": d.dataset, "Use in this study": d.part, "Model inventory": d.model.map(st.MNAME), "Status in the inventory": d.status,
        "Primary cells in the corpus, lower bound [%]": d.share_lo, "Primary cells in the corpus, upper bound [%]": d.share_hi,
        "Share of primary cells": d.share_state,
        "Cells in the corpus, lower bound [n]": d.corpus_lo, "Cells in the corpus, upper bound [n]": d.corpus_hi,
        "Primary rows of the study in the release [n]": d.primary_rows, "All rows of the study in the release [n]": d.all_rows,
        "All deposited rows in the corpus, lower bound [%]": 100 * d.corpus_lo / d.all_rows,
        "All deposited rows in the corpus, upper bound [%]": 100 * d.corpus_hi / d.all_rows,
        "Remark": d.remark,
    })
    notes = [
        "Status: listed; earlier version of the same data listed; not listed, public before the inventory; released after the inventory; not assessed. "
        "'Listed as part of the full atlas object': the lung atlas object that holds the study is listed.",
        "Primary cells in the corpus (the definition used in main Table 2, the same for every row): cells of the study in the documented corpus / rows of "
        "the study flagged as primary data in the CELLxGENE Census release of 2023-07-25. Lower and upper bound coincide when the study has its own "
        "dataset objects; for studies inside the lung atlas object only arithmetic bounds exist.",
        "All deposited rows in the corpus: the same numerator divided by all rows of the study in that release, including rows that are copies of "
        "primary rows held elsewhere. This second definition is given for comparison only; an earlier figure draft mixed the two.",
        "Share of primary cells, text: 'no primary cells in the snapshot' = every row of the study was flagged as a copy, so none was eligible for either "
        "corpus; 'not in the snapshot' = deposited after the release; 'not quantifiable' = no deposit joins to the inventory (all Geneformer rows).",
        "For the Asian Immune Diversity Atlas the counts refer to the earlier listed object; for the gastrointestinal atlas to the listed object of the study.",
        "Documented membership at study or object level; per-cell use in training cannot be determined.",
    ]
    return Sheet("S1c", "Table S1c. Training-record status of every dataset evaluated in this study, with cell counts behind the shares.", out,
                 notes=notes, sources=st.SRC, script=SCRIPT + " + scripts/status_table.py").finalize()


REASON = {"ALL_AMBIGUOUS": "all undetermined studies", "ARTICLE_NOT_AFTER_CUTOFF": "article public on or before the inventory cutoff",
          "EARLIER_UNLISTED": "deposited in the registry before the cutoff, not listed", "GEO_PUBLIC_BEFORE_CUTOFF": "linked GEO series public before the cutoff",
          "INTEGRATIVE_FLAG": "flagged as integrative or re-used data", "NO_DOI": "no DOI"}


def s1d() -> Sheet:
    import json
    import numpy as np
    from common import wilson
    lc = json.load(open(A / "label_counts.json"))
    amb = tsv(A / "ambiguous_call_rates.tsv")
    rows = []
    for m in ("UCE33L", "scCello"):
        lab = lc["labels"][m]
        rows += [(MODEL[m], "Studies in scope (human, CELLxGENE)", lc["families_in_scope"]),
                 (MODEL[m], "Inventory rows", lc["disclosure_records"][m]),
                 (MODEL[m], "Listed studies (positives)", lab["POSITIVE"]),
                 (MODEL[m], "Later studies (negatives)", lab["STRICT_NEGATIVE"]),
                 (MODEL[m], "Studies of undetermined status, excluded from the validation", lab["AMBIGUOUS"]),
                 (MODEL[m], "Later studies under the broader reuse rule", lc["labels_broad_rule"][m]["STRICT_NEGATIVE"]),
                 (MODEL[m], "Undetermined under the broader reuse rule", lc["labels_broad_rule"][m]["AMBIGUOUS"])]
        assert lab["POSITIVE"] + lab["STRICT_NEGATIVE"] + lab["AMBIGUOUS"] == lc["families_in_scope"]
        for k, v in lc["reasons"][m].items():
            rows.append((MODEL[m], "Undetermined, reason (a study can have several): " + REASON[k], v))
    g, gc = lc["labels"]["GeneformerV1"], lc["geneformer_citations"]
    rows += [(MODEL["GeneformerV1"], "Inventory rows", lc["disclosure_records"]["GeneformerV1"]),
             (MODEL["GeneformerV1"], "Distinct source citations", lc["geneformer_citations_total"]),
             (MODEL["GeneformerV1"], "Citations that are articles", lc["geneformer_article_citations"]),
             (MODEL["GeneformerV1"], "Article citations resolved to a DOI and evaluated (positives)", lc["geneformer_evaluable"]),
             (MODEL["GeneformerV1"], "Article citations not resolved, excluded", gc["NO_CANDIDATE_ACCEPTED"]),
             (MODEL["GeneformerV1"], "Citations that are not articles, excluded", gc["NOT_AN_ARTICLE"]),
             (MODEL["GeneformerV1"], "Resolved by a DOI written in the citation", gc["LITERAL_DOI"]),
             (MODEL["GeneformerV1"], "Resolved by bibliographic search in Crossref", gc["CROSSREF_BIBLIOGRAPHIC_ACCEPTED"]),
             (MODEL["GeneformerV1"], "Later studies (negatives; CELLxGENE studies released after the corpus)", g["STRICT_NEGATIVE"]),
             (MODEL["GeneformerV1"], "CELLxGENE studies not used (not later, not cited)", g["NOT_USED"]),
             (MODEL["GeneformerV1"], "CELLxGENE studies cited in the inventory, not used as queries", g["CITED_IN_INVENTORY_NOT_USED_AS_CXG_QUERY"])]
    assert lc["geneformer_article_citations"] - gc["NO_CANDIDATE_ACCEPTED"] == lc["geneformer_evaluable"]
    # cross-check against the citation table
    ct = tsv(A / "geneformer_citation_truth.tsv")
    assert len(ct) == lc["geneformer_citations_total"] and int(ct.is_article.sum()) == lc["geneformer_article_citations"] and int(ct.evaluable.sum()) == lc["geneformer_evaluable"]
    out = pd.DataFrame(rows, columns=["Model inventory", "Quantity", "Count [n]"])
    out["Out of [n]"] = np.nan
    out["Share [%]"] = np.nan
    out["Wilson 95% interval, lower [%]"] = np.nan
    out["Wilson 95% interval, upper [%]"] = np.nan
    q = amb[(amb["view"] == "PUB") & (amb.identifier_setting == "ids_masked") & (amb.disclosure_condition == "AS_PUBLISHED") & (amb.ambiguous_group == "ALL_AMBIGUOUS")]
    add = []
    for r in q.itertuples():
        lo, hi = wilson([r.n_called_possible_or_better], [r.n_families_with_view])
        add.append({"Model inventory": MODEL[r.model], "Quantity": "Undetermined studies called (publication record, inventory as published, identifiers hidden)",
                    "Count [n]": r.n_called_possible_or_better, "Out of [n]": r.n_families_with_view,
                    "Share [%]": 100 * r.n_called_possible_or_better / r.n_families_with_view,
                    "Wilson 95% interval, lower [%]": 100 * lo[0], "Wilson 95% interval, upper [%]": 100 * hi[0]})
    assert len(add) == 2
    out = pd.concat([out, pd.DataFrame(add)], ignore_index=True)
    out["__i"] = np.arange(len(out))
    out = order_by(out, **{"Model inventory": MODEL_ORDER, "__i": None}).drop(columns="__i")
    notes = [
        "Accounting of the validation sets behind Table S1a. A study is undetermined when it is not listed and cannot be shown to be later than the "
        "inventory (public before the cutoff, linked data public before the cutoff, flagged as integrative, or without a DOI); its true status is unknown, "
        "so it enters neither sensitivity nor specificity. The row 'undetermined studies called' gives how many of them the matcher called from "
        "publication records with the inventory as published and identifiers hidden, out of those that have a publication record; " + _amb_text(amb) + ".",
        "Table S1a counts the listed studies that have the record in question, which can be fewer than the positives given here.",
        f"Geneformer: the inventory cites sources as literature references. Of {lc['geneformer_citations_total']} distinct citations "
        f"{lc['geneformer_article_citations']} are articles; {lc['geneformer_evaluable']} resolved to a DOI and were evaluated, "
        f"{gc['NO_CANDIDATE_ACCEPTED']} did not resolve and were excluded. The Geneformer row of Table S1a therefore refers to the resolved citations only.",
    ]
    return Sheet("S1d", "Table S1d. Composition of the validation sets: listed, later and undetermined studies, and the Geneformer citation list.", out,
                 notes=notes + ["The interval of the share is a Wilson score interval computed from the two counts."],
                 sources=[rel(A / "label_counts.json"), rel(A / "ambiguous_call_rates.tsv"), rel(A / "geneformer_citation_truth.tsv") + " (cross-check)"],
                 script=SCRIPT).finalize()


def _amb_text(a):
    q = a[(a["view"] == "PUB") & (a.identifier_setting == "ids_masked") & (a.disclosure_condition == "AS_PUBLISHED") & (a.ambiguous_group == "ALL_AMBIGUOUS")].set_index("model")
    u, c = q.loc["UCE33L"], q.loc["scCello"]
    return (f"{int(u.n_called_possible_or_better)} of {int(u.n_families_with_view)} undetermined studies were called for UCE and "
            f"{int(c.n_called_possible_or_better)} of {int(c.n_families_with_view)} for scCello")


def build():
    return [s1a(), s1b(), s1c(), s1d()]


if __name__ == "__main__":
    for s in build():
        print(s.name, s.df.shape)
        print(s.df.head(4).to_string())
