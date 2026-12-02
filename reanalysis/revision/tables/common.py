"""Shared paths, label maps and writers for the manuscript tables (tables_v1).

Every number written by the build scripts is read from a result file; this module holds
only paths, display names (text) and the workbook/TSV/Markdown writers.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

L0 = Path("/path/to/local_workspace/work/as_revision_20261102")
L = L0 / "revision_local"
OUT = L / "tables_v1"
TSV = OUT / "tsv"
LOGS = OUT / "build_logs"
FIG = L / "figures_v1"
DER = FIG / "derived"
SD = FIG / "final" / "source_data"

for _p in (OUT, TSV, LOGS):
    _p.mkdir(parents=True, exist_ok=True)


def rel(p) -> str:
    """Path relative to the revision folder (for source notes)."""
    p = Path(p)
    try:
        return str(p.relative_to(L))
    except ValueError:
        try:
            return "../" + str(p.relative_to(L0))
        except ValueError:
            return str(p)


def tsv(path, **kw) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t", low_memory=False, **kw)


# ----------------------------------------------------------------------------- display names
COHORT = {"blood": "Blood", "skin": "Skin", "lung": "Lung", "hiha": "Blood"}
COHORT_ORDER = ["Blood", "Skin", "Lung"]
ENC = {"geneformer": "Geneformer", "scgpt": "scGPT", "uce4": "UCE 4-layer", "uce33": "UCE 33-layer"}
ENC_ORDER = ["Geneformer", "scGPT", "UCE 4-layer", "UCE 33-layer"]
EXPR_PUB = "Expression, published baseline"
EXPR_5K = "Expression, 5,000 genes, 50 PCs"
REP = {**ENC, "expression": EXPR_PUB, "expression_r5000ps": EXPR_5K}
REP_ORDER = [EXPR_PUB, EXPR_5K] + ENC_ORDER
LEVEL_ROLE = {"AIFI_L1": "coarse", "AIFI_L2": "intermediate", "AIFI_L3": "fine", "Cell_type": "coarse",
              "Cell_type_granular_v2": "fine", "coarse_label": "coarse", "fine_label": "fine"}
LEVEL_ORDER = {"coarse": 1, "intermediate": 2, "fine": 3}
NORM = {"raw": "Raw counts", "cp10k": "CP10K", "log1p_raw": "log1p(raw counts)", "log1p_cp10k": "log1p(CP10K)"}
GSEL = {"R1000": "1,000 genes by raw-count variance", "L1000": "1,000 genes by variance of log-normalized values",
        "R5000": "5,000 genes by raw-count variance", "L5000": "5,000 genes by variance of log-normalized values"}
INPUT = {"G": "Standardized genes", "Ps": "50 PCs", "Pu": "50 PCs of unscaled genes"}
STATUS = {"below_expression": "below", "above_expression": "above", "not_distinguishable": "interval includes 0",
          "below_published": "below", "above_published": "above"}
TREND = {"toward_expression": "toward expression", "toward_encoder": "toward encoder",
         "no_detectable_change": "no detectable change", "toward_new_arm": "toward the 5,000-gene baseline",
         "toward_published": "toward the published baseline"}

DEF_EXPR_PUB = ("Expression, published baseline: log1p(CP10K), the 1,000 genes with the highest raw-count variance, "
                "standardized genes given to the classifier.")
DEF_EXPR_5K = ("Expression, 5,000 genes, 50 PCs: log1p(CP10K), the 5,000 genes with the highest raw-count variance, "
               "standardized, first 50 principal components, standardized.")
DEF_ENDPOINT = ("Macro recall: recall averaged over the true labels present in each test donor, then averaged over "
                "test donors with equal weight. Accuracy: share of scored cells predicted correctly, donors weighted equally.")
DEF_INTERVAL = ("Intervals: 2.5th to 97.5th percentile of 5,000 resamples of the test donors, with the fitted classifiers "
                "held fixed (no refitting).")
DEF_SCOPE = ("Scoring scope: 'all query cells' keeps every held-out cell in the denominator; 'labels seen in training' "
             "scores only the held-out cells whose true label occurred in the training fold.")


def level_table() -> pd.DataFrame:
    """Labels per cohort and level, read from figures_v1/derived/label_level_counts.tsv."""
    d = tsv(DER / "label_level_counts.tsv")
    d["Cohort"] = d.cohort.map(COHORT)
    d["role"] = d.label_level.map(LEVEL_ROLE)
    return d


_LV = None


def n_labels(cohort_key: str, level: str) -> int:
    global _LV
    if _LV is None:
        _LV = level_table().set_index(["cohort", "label_level"]).n_labels
    ck = "blood" if cohort_key == "hiha" else cohort_key
    return int(_LV.loc[(ck, level)])


def cfg_name(norm, sel, rep) -> str:
    return f"{NORM[norm]}; {GSEL[sel]}; {INPUT[rep]}"


def neutral_tokens(s: str) -> str:
    """Replace internal configuration codes in free text by neutral names."""
    if not isinstance(s, str):
        return s
    m = {"log1p_cp10k": "log1p(CP10K)", "log1p_raw": "log1p(raw counts)", "cp10k": "CP10K", "raw": "raw counts",
         "R1000": "1,000 genes by raw-count variance", "L1000": "1,000 genes by log-normalized variance",
         "R5000": "5,000 genes by raw-count variance", "L5000": "5,000 genes by log-normalized variance",
         "Ps": "50 PCs", "Pu": "50 PCs of unscaled genes", "G": "standardized genes",
         "log-normalised": "log-normalized"}
    pat = (r"\blog1p_cp10k\b|\blog1p_raw\b|\bcp10k\b|\braw\b(?!-)|\bR1000\b|\bL1000\b|\bR5000\b|\bL5000\b|"
           r"\bPs\b|\bPu\b|\bG\b|log-normalised")
    return re.sub(pat, lambda x: m[x.group(0)], s)   # single pass: replacements are never re-scanned


# ----------------------------------------------------------------------------- reader-facing data source (no paths)
# The workbooks name the analysis a sheet comes from in words; the file paths stay in build_logs/*.json and BUILD_NOTES.md.
SOURCE_RULES = [
    (r"A_provenance_validation", "record-matching validation of the training inventories"),
    (r"F_cell_level_coverage", "cell-level coverage analysis of the training corpora"),
    (r"fig2G_status_matrix", "status of the lung atlas studies in the Geneformer citation list"),
    (r"cohort_sizes|label_level_counts", "cell, donor and label counts of the matched cohorts"),
    (r"E1_scale_readout", "matched-cohort annotation benchmark (training size and classifier)"),
    (r"E1b_expression_r5000ps", "matched-cohort annotation benchmark with the 5,000-gene, 50-PC expression baseline"),
    (r"E2_expression_factorial", "factorial experiment of the expression baseline"),
    (r"E2b_embedding_pcs", "embedding-PC control"),
    (r"E3_input_truncation", "input-truncation analysis"),
    (r"hiha_common_readback", "blood matched-cohort annotation results"),
    (r"skin34k", "skin matched-cohort annotation results"),
    (r"D_lung_encoders", "lung matched-cohort annotation results"),
    (r"C1b?_integration", "batch-integration benchmark"),
    (r"C2_perturbation", "perturbation-prediction benchmark"),
    (r"reference_extension|reference_composition", "blood two-reference experiment (AIDA v2 and OneK1K)"),
    (r"indonesia_reference_transfer", "blood three-reference experiment"),
    (r"indonesia_reference_mapping", "label transfer between the Indonesian reference and the Azimuth blood reference"),
    (r"B2_lung_reference_transfer", "lung reference experiment"),
    (r"robustness_A1", "lung reference experiment, redrawn and larger panels"),
    (r"G1_reference_encoders", "lung references embedded by the four encoders"),
]


# Source-data columns that only point to internal result files; left out of Source_Data.xlsx (panel -> columns).
SD_DROP = {"6A": ["per_cell_file"]}


def describe_sources(sources) -> str:
    """Plain description of the analyses behind a list of source paths; raises if a path matches no rule."""
    out = []
    for s in sources:
        hit = [d for pat, d in SOURCE_RULES if re.search(pat, s)]
        if not hit:
            raise KeyError(f"no plain description for source {s!r}; add a rule to SOURCE_RULES")
        out += [d for d in hit if d not in out]
    return "Data source: results of the " + "; ".join(out) + "."


# ----------------------------------------------------------------------------- sheet container and writers
@dataclass
class Sheet:
    name: str                     # sheet name, e.g. "S1a"
    title: str                    # one-line title (row 1)
    df: pd.DataFrame              # final column names, units in square brackets
    fmt: dict = field(default_factory=dict)      # column -> 'int' | 'pct' | 'pp' | 'score' | 'num4' | 'text'
    notes: list = field(default_factory=list)    # lines of the Notes block
    sources: list = field(default_factory=list)  # source files (relative to revision_local)
    script: str = ""
    posthoc: bool = False

    def finalize(self) -> "Sheet":
        d = self.df.copy()
        for c in d.columns:
            k = self.fmt.get(c)
            if k is None:
                if c.endswith("[%]") or c.endswith("[percentage points]"):
                    k = "pct"
                elif c.endswith("[n]"):
                    k = "int"
                elif c.endswith("[score]") or c.endswith("[0-1]"):
                    k = "score"
                elif pd.api.types.is_bool_dtype(d[c]):
                    k = "text"
                elif pd.api.types.is_integer_dtype(d[c]):
                    k = "int"
                elif pd.api.types.is_float_dtype(d[c]):
                    k = "score"
                else:
                    k = "text"
                self.fmt[c] = k
            if k in ("pct", "pp"):
                d[c] = pd.to_numeric(d[c], errors="coerce").astype(float).round(2)
            elif k == "score":
                d[c] = pd.to_numeric(d[c], errors="coerce").astype(float).round(3)
            elif k == "num4":
                d[c] = pd.to_numeric(d[c], errors="coerce").astype(float).round(4)
            elif k == "int":
                v = pd.to_numeric(d[c], errors="coerce")
                assert (v.dropna() == v.dropna().round()).all(), (self.name, c)
                d[c] = v.astype("Int64")
            else:
                if pd.api.types.is_bool_dtype(d[c]):
                    d[c] = d[c].map({True: "yes", False: "no"})
        self.df = d.reset_index(drop=True)
        return self


NUMFMT = {"int": "#,##0", "pct": "0.00", "pp": "0.00", "score": "0.000", "num4": "0.0000"}


def write_workbook(path: Path, sheets: list, contents_title: str, contents_extra: list | None = None,
                   contents_cols: tuple = ("Sheet", "Title", "Rows [n]", "Columns [n]")):
    import xlsxwriter

    wb = xlsxwriter.Workbook(str(path), {"nan_inf_to_errors": False})
    f_title = wb.add_format({"bold": True, "font_size": 11})
    f_head = wb.add_format({"bold": True, "text_wrap": True, "valign": "top", "bottom": 1})
    f_note_h = wb.add_format({"bold": True})
    f_text = wb.add_format({})
    fmts = {k: wb.add_format({"num_format": v}) for k, v in NUMFMT.items()}

    # ---- Contents
    ws = wb.add_worksheet("Contents")
    ws.write(0, 0, contents_title, f_title)
    for j, c in enumerate(contents_cols):
        ws.write(2, j, c, f_head)
    for i, s in enumerate(sheets):
        ws.write(3 + i, 0, s.name)
        ws.write(3 + i, 1, s.title)
        ws.write_number(3 + i, 2, len(s.df), fmts["int"])
        ws.write_number(3 + i, 3, s.df.shape[1], fmts["int"])
    ws.freeze_panes(3, 0)
    ws.set_column(0, 0, 14)
    ws.set_column(1, 1, 110)
    ws.set_column(2, 3, 12)
    r = 3 + len(sheets) + 1
    if contents_extra:
        ws.write(r, 0, "Notes", f_note_h)
        for k, line in enumerate(contents_extra):
            ws.write(r + 1 + k, 0, line)

    # ---- data sheets
    for s in sheets:
        ws = wb.add_worksheet(s.name)
        d = s.df
        ws.write(0, 0, s.title, f_title)
        for j, c in enumerate(d.columns):
            ws.write(2, j, c, f_head)
        for j, c in enumerate(d.columns):
            k = s.fmt.get(c, "text")
            col = d[c]
            for i, v in enumerate(col.tolist()):
                if v is None or v is pd.NA or (isinstance(v, float) and np.isnan(v)):
                    continue
                if k in fmts:
                    ws.write_number(3 + i, j, float(v), fmts[k])
                else:
                    ws.write_string(3 + i, j, str(v), f_text)
            # width
            if k in fmts:
                w = max(9, min(16, max(len(x) for x in c.split(" ")) + 2))
                w = max(w, min(18, int(len(c) / 2.2) + 2))
            else:
                lens = col.dropna().astype(str).str.len()
                body = int(lens.quantile(0.95)) if len(lens) else 8
                w = max(10, min(60, max(body + 2, int(len(c) / 2) + 2)))
            ws.set_column(j, j, w)
        ws.set_row(2, 15 * max(1, min(4, max(int(np.ceil(len(c) / 14)) for c in d.columns))))
        ws.freeze_panes(3, 0)
        r = 3 + len(d) + 1
        ws.write(r, 0, "Notes", f_note_h)
        lines = list(s.notes) + [describe_sources(s.sources)]          # paths stay in build_logs/<tag>.json
        for k, line in enumerate(lines):
            ws.write_string(r + 1 + k, 0, line)
    wb.close()


def write_tsv(s: Sheet, folder: Path = TSV, prefix: str = ""):
    d = s.df.copy()
    for c in d.columns:
        k = s.fmt.get(c, "text")
        if k in ("pct", "pp"):
            d[c] = d[c].map(lambda v: "" if pd.isna(v) else f"{v:.2f}")
        elif k == "score":
            d[c] = d[c].map(lambda v: "" if pd.isna(v) else f"{v:.3f}")
        elif k == "num4":
            d[c] = d[c].map(lambda v: "" if pd.isna(v) else f"{v:.4f}")
        elif k == "int":
            d[c] = d[c].map(lambda v: "" if pd.isna(v) else str(int(v)))
    d.to_csv(folder / f"{prefix}{s.name}.tsv", sep="\t", index=False)


def log_sheets(tag: str, sheets: list):
    rec = [dict(sheet=s.name, title=s.title, rows=len(s.df), columns=s.df.shape[1], script=s.script,
                sources=s.sources, post_hoc=s.posthoc) for s in sheets]
    (LOGS / f"{tag}.json").write_text(json.dumps(rec, indent=1))


def md_table(df: pd.DataFrame, fmt: dict | None = None, align: dict | None = None) -> str:
    fmt = fmt or {}
    cols = list(df.columns)

    def cell(c, v):
        if v is None or v is pd.NA or (isinstance(v, float) and np.isnan(v)):
            return "–"
        k = fmt.get(c)
        if k == "int":
            return f"{int(v):,}"
        if k in ("pct", "pp"):
            return f"{float(v):.2f}"
        if k == "pct1":
            return f"{float(v):.1f}"
        return str(v)

    out = ["| " + " | ".join(cols) + " |",
           "|" + "|".join("---:" if fmt.get(c) in ("int", "pct", "pp", "pct1") else "---" for c in cols) + "|"]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(cell(c, r[c]) for c in cols) + " |")
    return "\n".join(out)


def wilson(k, n, z: float = 1.959963984540054):
    """Wilson score interval for k successes of n (arrays), as fractions."""
    k = np.asarray(k, dtype=float); n = np.asarray(n, dtype=float)
    p = k / n
    den = 1 + z ** 2 / n
    mid = (p + z ** 2 / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return np.clip(mid - half, 0, 1), np.clip(mid + half, 0, 1)


def order_by(df: pd.DataFrame, **orders) -> pd.DataFrame:
    """Stable sort by the given columns using explicit category orders (list) or natural order (None)."""
    d = df.copy()
    keys = []
    for c, o in orders.items():
        k = f"__k_{c}"
        if o is None:
            d[k] = d[c]
        else:
            m = {v: i for i, v in enumerate(o)}
            d[k] = d[c].map(lambda v: m.get(v, len(m)))
        keys.append(k)
    return d.sort_values(keys, kind="stable").drop(columns=keys).reset_index(drop=True)
