"""Re-open the workbooks and check structure and expected values. Writes build_logs/CHECK_REPORT.txt."""
import re
import sys

import openpyxl
import pandas as pd

from common import LOGS, OUT, L, SD, SD_DROP

BAD = re.compile(r"uce33|uce4\b|uce_4l|uce_33l|scgpt_cp|_counts\b|\bR5000\b|\bR1000\b|\bL1000\b|\bL5000\b|\bPs\b|\bPu\b|log1p_cp10k|log1p_raw|AIFI_L|__gate|"
                 r"knn-|workstream|ids_masked|REGISTRY_|tissue_heldout|random_cell|agg_total|xline|_warning|_buffer|_control|expression_r5000ps|hiha|"
                 r"E1b|E2b|\bC1b?\b")
# file paths, workstream folders and build artefacts must not reach readers (any cell of any sheet, Contents included)
PATHY = re.compile(r"\.tsv|\.py\b|\.json|\.csv|\.gz\b|_v\d\b|_v\d/|/results/|figures_v1|tables_v1|manuscript_v\d|derived/|BUILD_NOTES|workstream|"
                   r"\bA_provenance|\bB2_|\bC1b?_|\bC2_|\bD_lung|\bE[123]b?_|\bF_cell|\bG[12]_|TODO|placeholder|to be confirmed", re.I)
out, fails = [], []


def say(ok, msg):
    out.append(("PASS  " if ok else "FAIL  ") + msg)
    if not ok:
        fails.append(msg)


def load(path, allow_codes_in=()):
    wb = openpyxl.load_workbook(path, data_only=True)
    sheets = {}
    for ws in wb.worksheets:
        rows = list(ws.iter_rows(values_only=True))
        title = rows[0][0]
        if ws.title == "Contents":
            sheets[ws.title] = (title, None, rows)
            continue
        ok_layout = isinstance(title, str) and all(v is None for v in rows[1]) and all(isinstance(v, str) for v in rows[2] if v is not None)
        header = [v for v in rows[2] if v is not None]
        n = len(header)
        data = []
        for r in rows[3:]:
            if all(v is None for v in r[:n]):
                break
            data.append(r[:n])
        d = pd.DataFrame(data, columns=header)
        rest = rows[3 + len(data):]
        has_notes = any(r[0] == "Notes" for r in rest)
        has_source = any(isinstance(r[0], str) and r[0].startswith("Data source: ") for r in rest)
        bold = all(ws.cell(3, j + 1).font.bold for j in range(n))
        frozen = ws.freeze_panes == "A4"
        empty_cols = [c for c in d.columns if d[c].isna().all() or (d[c].astype(str).str.strip() == "").all()]
        dup = int(d.duplicated().sum())
        texts = [str(title)] + header + [str(v) for c in d.columns if c not in allow_codes_in for v in d[c].dropna().unique() if isinstance(v, str)] + \
                [r[0] for r in rest if isinstance(r[0], str)]
        bad = sorted({m.group(0) for t in texts for m in [BAD.search(t)] if m})
        sheets[ws.title] = (title, d, dict(layout=ok_layout, notes=has_notes, source=has_source, bold=bold, frozen=frozen, empty=empty_cols, dup=dup, bad=bad))
    return sheets


def num(d, col):
    return pd.to_numeric(d[col], errors="coerce")


# ----------------------------------------------------------------------------- supplementary workbook
S = load(OUT / "Supplementary_Tables_S1-S6.xlsx")
say("Contents" in S and list(S)[0] == "Contents", f"supplementary workbook: first sheet is Contents; {len(S) - 1} table sheets")
for name, (title, d, info) in S.items():
    if d is None:
        continue
    ok = info["layout"] and info["notes"] and info["source"] and info["bold"] and info["frozen"] and not info["empty"] and info["dup"] == 0 and not info["bad"] and len(d) > 0
    say(ok, f"{name}: {len(d)} rows x {d.shape[1]} columns; empty columns {info['empty']}; duplicated rows {info['dup']}; internal codes {info['bad']}; "
            f"title/blank/header {info['layout']}; bold header {info['bold']}; frozen {info['frozen']}; notes {info['notes']}; sources {info['source']}")
    t = pd.read_csv(OUT / "tsv" / f"{name}.tsv", sep="\t")
    say(t.shape == d.shape, f"{name}: TSV has the same shape as the sheet ({t.shape})")

d = S["S1a"][1]
r = d[(d["Model inventory"] == "UCE 33-layer") & (d["Record of the query study"] == "Publication record") & (d["Inventory form"] == "As published") & (d["Identifiers"] == "hidden")].iloc[0]
say(r["Listed studies called [n]"] == 79 and r["Listed studies with this record [n]"] == 108 and abs(r["Listed studies called [%]"] - 73.15) < 0.011,
    f"S1a: UCE published inventory, publication record: {r['Listed studies called [n]']}/{r['Listed studies with this record [n]']} = {r['Listed studies called [%]']}% "
    f"(Wilson {r['Wilson 95% interval, lower [%]']}-{r['Wilson 95% interval, upper [%]']}); expected 79/108 (73.1%)")
say(not any("ootstrap" in c for c in d.columns), "S1a: one interval type (Wilson) only")
say((num(d, "Later studies called [n]") == 0).all(), "S1a: no later study called in any condition")

d = S["S2b"][1]
q = d[(d["Cohort"] == "Blood") & (d["Label level"] == "fine") & (d["Minus"] == "Expression, published baseline") & (d["Scoring scope"] == "all query cells")].set_index("Representation")
got = [q.loc[k, "Macro recall difference [percentage points]"] for k in ("Geneformer", "scGPT", "UCE 4-layer", "UCE 33-layer")]
say(got == [-5.8, -12.04, 3.67, 5.59], f"S2b: blood, fine labels, encoder minus published expression = {got}; expected -5.80 / -12.04 / +3.67 / +5.59")

d = S["S3d"][1]
q = d[(d["Label level"] == "fine") & (d["Endpoint"] == "Macro recall") & (d["Configurations compared"] == "32 factorial configurations")].set_index("Cohort")
got = [q.loc[k, "Range [percentage points]"] for k in ("Blood", "Skin", "Lung")]
say(got == [17.88, 10.17, 8.08], f"S3d: range across the 32 configurations (fine labels, macro recall) = {got}; expected 17.88 / 10.17 / 8.08")

d = S["S6g"][1]
q = d[(d["Labels [n]"] == 8) & (d["References compared"] == "five references") & (d.iloc[:, 2] == "no") & (d["Summary"].str.startswith("spread")) & (d["Score"] == "accuracy")].set_index("Label composition")
got = [q.loc["original", "Value [percentage points]"], q.loc["matched", "Value [percentage points]"]]
say(got == [6.91, 4.45], f"S6g: lung, five references, spread in accuracy original -> matched = {got}; expected 6.91 -> 4.45")

# further values
say(len(S) - 1 == 35 and {n[:2] for n in S if n != "Contents"} == {"S1", "S2", "S3", "S4", "S5", "S6"}, f"supplementary workbook: six tables, {len(S) - 1} sheets: {[n for n in S if n != 'Contents']}")
cn = [r[0] for r in S["Contents"][2][3:] if isinstance(r[0], str) and re.fullmatch(r"S\d[a-z]", r[0])]
say(cn == [n for n in S if n != "Contents"], "supplementary Contents lists every table sheet in workbook order")

# ---- input truncation (S3h, S3i), re-read from the result files
E3T = L / "E3_input_truncation/results/tables"
d = S["S3h"][1]
say(len(d) == 224 and S["S3h"][0].startswith("Table S3h. Input truncation (post hoc)"),
    f"S3h: {len(d)} rows (7 cohort-label levels x 2 endpoints x 4 encoders x 2 baselines x 2 library-size variants); title marked post hoc")
ce = pd.read_csv(E3T / "contrasts_long.tsv", sep="\t")
ce = ce[(ce.family == "encoder_minus_masked_to_own_input") & (ce.label_level.isin(["AIFI_L3", "Cell_type_granular_v2", "fine_label"])) & (ce.endpoint == "macro_recall")
        & (ce.configuration == "S") & (ce.library_size == "masked_totals")].set_index(["cohort", "encoder"]).estimate
q = d[(d["Label level"] == "fine") & (d["Endpoint"] == "Macro recall") & (d["Expression baseline"] == "Expression, 5,000 genes, 50 PCs")
      & (d["Library size of the masked baseline from"] == "masked counts (primary)")].set_index(["Cohort", "Encoder"])["Encoder minus masked baseline [percentage points]"]
pairs = [("blood", "Blood", "scgpt", "scGPT"), ("blood", "Blood", "uce33", "UCE 33-layer"), ("lung", "Lung", "scgpt", "scGPT"), ("skin", "Skin", "geneformer", "Geneformer")]
got = [q.loc[(C, E)] for _, C, _, E in pairs]
exp = [round(100 * ce.loc[(c, e)], 2) for c, _, e, _ in pairs]
say(all(abs(a - b) < 1e-9 for a, b in zip(got, exp)) and [round(v, 1) for v in got] == [-2.2, 2.4, 3.5, -11.6],
    f"S3h: fine labels, macro recall, encoder minus 5,000-gene baseline masked to its input (blood scGPT, blood UCE 33-layer, lung scGPT, skin Geneformer) = {got}; "
    f"source {exp}; README -2.2 / +2.4 / +3.5 / -11.6")
d = S["S3i"][1]
ms = pd.read_csv(E3T / "mask_summary.tsv", sep="\t").set_index(["cohort", "model"])
q = d.set_index(["Cohort", "Input of"])["Share of the cell's counts on genes in the input, median over cells [%]"]
got = [q.loc[("Blood", "scGPT")], q.loc[("Lung", "Geneformer")], q.loc[("Skin", "UCE (one input for both depths)")]]
exp = [round(100 * ms.loc[k, "median_count_share"], 2) for k in (("blood", "scgpt_cp"), ("lung", "geneformer_v1"), ("skin", "uce"))]
say(len(d) == 9 and got == exp, f"S3i: 9 rows; median share of counts in the input (blood scGPT, lung Geneformer, skin UCE) = {got}; source {exp}")

# ---- lung references embedded with the encoders (S6j to S6l), re-read from the result files
G1T = L / "G1_reference_encoders/results/tables"
for nm, n in (("S6j", 60), ("S6k", 80), ("S6l", 320)):
    say(len(S[nm][1]) == n and "27 donors, 19,757 cells; not the 37-donor query" in S[nm][0], f"{nm}: {len(S[nm][1])} rows; title names the 27-donor, 19,757-cell query")
sc = pd.read_csv(G1T / "scores_long.tsv", sep="\t")
sc = sc[(sc.role == "primary") & sc.label.isna()].set_index(["arm", "reference", "composition", "endpoint"]).value
d = S["S6j"][1].set_index(["Representation", "Reference study", "Label composition of the reference"])
got = [d.loc[("Geneformer", "Misharin_Budinger_2018", "original"), "Macro recall [%]"], d.loc[("Expression, published baseline", "Schiller_2021", "matched"), "Accuracy [%]"]]
exp = [round(100 * sc.loc[("geneformer", "Misharin_Budinger_2018", "native", "macro_recall")], 2), round(100 * sc.loc[("expr_P", "Schiller_2021", "matched", "donor_equal_accuracy")], 2)]
say(got == exp, f"S6j: Geneformer/Misharin_Budinger_2018/original macro recall and published baseline/Schiller_2021/matched accuracy = {got}; source {exp}")
d = S["S6k"][1]
q = d[(d["Minus"] == "Expression, published baseline") & (d["Label composition of the reference"] == "original")].set_index(["Encoder", "Reference study"])
got = [q.loc[("Geneformer", r), "Macro recall, encoder minus expression [percentage points]"] for r in ("Misharin_Budinger_2018", "Lafyatis_Rojas_2019", "Teichmann_Meyer_2019", "Meyer_2021", "Schiller_2021")]
say([round(v / 100, 3) for v in got] == [0.037, -0.036, -0.044, -0.004, -0.069],
    f"S6k: Geneformer minus published baseline, macro recall, original composition, five references = {got}; README +0.037 / -0.036 / -0.044 / -0.004 / -0.069")
dc = pd.read_csv(G1T / "direction_changes.tsv", sep="\t")
src = dc[dc.direction_change_both_intervals_exclude_0].groupby(["expression_arm", "endpoint"]).size()
d = S["S6l"][1]
got = d[d["Direction change (opposite signs, both intervals exclude 0)"] == "yes"].groupby(["Minus", "Endpoint"]).size()
g = [int(got.loc[("Expression, published baseline", "Macro recall")]), int(got.loc[("Expression, published baseline", "Accuracy")]),
     int(got.loc[("Expression, 5,000 genes, 50 PCs", "Macro recall")]), int(got.loc[("Expression, 5,000 genes, 50 PCs", "Accuracy")])]
e = [int(src.loc[("expr_P", "macro_recall")]), int(src.loc[("expr_P", "donor_equal_accuracy")]), int(src.loc[("expr_S", "macro_recall")]), int(src.loc[("expr_S", "donor_equal_accuracy")])]
say(g == e == [16, 7, 16, 8], f"S6l: direction changes against the published baseline (macro recall, accuracy) and the 5,000-gene baseline = {g}; source {e}; README 16 / 7 and 16 / 8")
dd = S["S1d"][1]
d = dd.set_index(["Model inventory", "Quantity"])["Count [n]"]
say(d[("UCE 33-layer", "Studies of undetermined status, excluded from the validation")] == 166 and d[("scCello", "Studies of undetermined status, excluded from the validation")] == 156
    and d[("UCE 33-layer", "Studies in scope (human, CELLxGENE)")] == 339 and d[("Geneformer V1-10M", "Citations that are articles")] == 111
    and d[("Geneformer V1-10M", "Article citations not resolved, excluded")] == 3, "S1d: undetermined studies 166 and 156 of 339; Geneformer 111 article citations, 3 unresolved")
q = dd[dd["Quantity"].str.startswith("Undetermined studies called")].set_index("Model inventory")
say((q.loc["UCE 33-layer", "Count [n]"], q.loc["UCE 33-layer", "Out of [n]"], q.loc["scCello", "Count [n]"], q.loc["scCello", "Out of [n]"]) == (3, 157, 0, 147),
    "S1d: calls among undetermined studies 3/157 (UCE) and 0/147 (scCello)")
d = S["S3f"][1]
q = d[(d["Label level"] == "fine") & (d["Configurations compared"] == "32 factorial configurations") & (d["Endpoint"] == "Macro recall")].set_index(["Cohort", "Encoder"])
got = [tuple(int(v) for v in q.loc[(c, "UCE 33-layer")].iloc[-3:]) for c in ("Blood", "Skin", "Lung")]
say(got == [(19, 5, 8), (4, 5, 23), (15, 17, 0)], f"S3f: UCE 33-layer higher / includes 0 / lower across the 32 configurations = {got}; overview 19/5/8, 4/5/23, 15/17/0")
say(set(d["Endpoint"]) == {"Macro recall", "Accuracy"} and set(S["S4b"][1]["Endpoint"]) == {"Macro recall", "Accuracy"}, "S3f and S4b carry accuracy next to macro recall")
d = S["S4b"][1]
q = d[(d["Endpoint"] == "Macro recall") & (d["Scoring scope"] == "all query cells") & (d["Representation"].isin(["Geneformer", "scGPT", "UCE 4-layer", "UCE 33-layer"]))]
got = {m: q[q["Minus"] == m]["Trend class"].value_counts().to_dict() for m in q["Minus"].unique()}
say(got["Expression, published baseline"] == {"toward expression": 19, "no detectable change": 5} and got["Expression, 5,000 genes, 50 PCs"] == {"toward expression": 21, "no detectable change": 3},
    f"S4b: trend classes on macro recall {got}; overview 19/5/0 and 21/3/0")
d = S["S1c"][1]
q = d[(d["Dataset"].str.startswith("Asian Immune")) & (d["Model inventory"] != "Geneformer V1-10M")]
say((q["Status in the inventory"] == "earlier version of the same data listed").all() and list(q["Primary cells in the corpus, lower bound [%]"]) == [100.0, 80.57],
    "S1c: AIDA v2 rows say 'earlier version of the same data listed' with primary-cell shares 100.00 and 80.57")
d = S["S6e"][1]
say(d["Reference study"].nunique() == 7 and (d["Reference set"] == "one of the five references").sum() == 20, "S6e: seven fitted lung references, the five primary ones flagged")
d = S["S5c"][1]
say(d["Split"].nunique() == 8 and d["Metric"].nunique() == 3 and d["Test perturbations [n]"].notna().all(), "S5c: 8 splits, 3 metrics, test perturbations per split present")
for t in ("Table1", "Table2", "Table3"):
    say((OUT / f"{t}.md").exists() and (OUT / f"{t}.tsv").exists() and len(pd.read_csv(OUT / f"{t}.tsv", sep="\t")) > 0, f"{t}.md and {t}.tsv written")
t2 = pd.read_csv(OUT / "Table2.tsv", sep="\t").set_index("Dataset")
say(t2.loc["Asian Immune Diversity Atlas, data freeze v2", "UCE: status"] == "earlier version of the same data listed"
    and t2.loc["Human Lung Cell Atlas, study Banovich_Kropski_2020", "UCE: primary cells in corpus [%]"] == "no primary cells in the snapshot",
    "Table 2: AIDA row corrected; lung cohort study listed through the atlas object with no primary cells in the snapshot")
rem = t2["Remark"].fillna("")
say(rem.str.split().str.len().max() <= 14 and "v2 object used here not listed" in rem.loc["Asian Immune Diversity Atlas, data freeze v2"]
    and t2.loc["Asian Immune Diversity Atlas, data freeze v2", "scCello: status"] == "earlier version of the same data listed",
    f"Table 2: remarks are short (at most {rem.str.split().str.len().max()} words); AIDA reads 'earlier version of the same data listed', v2 object not listed")
t1 = pd.read_csv(OUT / "Table1.tsv", sep="\t", dtype=str).fillna("")
runs = t1[t1["Role in this study"] != ""]
say(not ((t1["Role in this study"] == t1["Role in this study"].shift()) & (t1["Role in this study"] != "")).any() and len(runs) == 11 and len(t1) == 23
    and "query of the encoder reference experiment" in t1.loc[t1.Dataset == "Lung cohort", "Role in this study"].iloc[0],
    f"Table 1: 23 rows; role stated once per run of identical roles ({len(runs)} statements); lung cohort also named as query of the encoder reference experiment")

# ----------------------------------------------------------------------------- source data workbook
D = load(OUT / "Source_Data.xlsx")
SDF = {f"Fig{f.stem.replace('Figure', '')}": f for f in SD.glob("Figure*.tsv")}
say(list(D)[0] == "Contents" and set(D) - {"Contents"} == set(SDF),
    f"source data workbook: Contents + {len(D) - 1} panel sheets, one for each of the {len(SDF)} files in figures_v1/final/source_data "
    f"(missing {sorted(set(SDF) - set(D))}, extra {sorted(set(D) - {'Contents'} - set(SDF))})")
stale = sorted(q.name for q in (OUT / "tsv").glob("SourceData_*.tsv") if q.name[len("SourceData_"):-4] not in SDF)
say(not stale, f"no SourceData TSV for a panel that no longer exists {stale}")
known_dup = set()
nbad = []
for name, f in sorted(SDF.items()):
    if name not in D:
        continue
    src, d = pd.read_csv(f, sep="\t", low_memory=False).drop(columns=SD_DROP.get(name[3:], [])), D[name][1]
    neu = pd.read_csv(OUT / "tsv" / f"SourceData_{name}.tsv", sep="\t", low_memory=False)
    ok = list(src.columns) == list(d.columns) and len(src) == len(d) == len(neu)
    for c in src.columns if ok else []:
        if pd.api.types.is_numeric_dtype(src[c]) and not pd.api.types.is_bool_dtype(src[c]):
            x, y = src[c].astype(float), pd.to_numeric(d[c], errors="coerce").astype(float)
            ok &= bool(((x - y).abs() <= 1e-14 * x.abs() + 1e-300).where(x.notna(), y.isna()).all())   # xlsx keeps 16 significant digits
        elif pd.api.types.is_bool_dtype(src[c]):
            ok &= bool((src[c].map({True: "yes", False: "no"}) == d[c]).all())
        else:
            x, y = neu[c].astype(object).where(neu[c].notna(), None), d[c].astype(object).where(d[c].notna(), None)
            ok &= bool((x.astype(str) == y.astype(str)).all())
    if not ok:
        nbad.append(name)
say(not nbad, f"source data: every sheet has the columns and rows of its figure TSV; numbers equal to 16 significant digits (xlsx precision), yes/no for true/false, text equals the neutral-name TSV (mismatch {nbad})")
for name, (title, d, info) in D.items():
    if d is None:
        continue
    bad = [b for b in info["bad"]]
    ok = info["layout"] and info["notes"] and info["source"] and info["bold"] and info["frozen"] and not info["empty"] and (info["dup"] == 0 or name in known_dup) and len(d) > 0 and not bad
    say(ok, f"{name}: {len(d)} rows x {d.shape[1]} columns; empty columns {info['empty']}; duplicated rows {info['dup']}"
            + (" (two sampled cells with identical values in the source file; kept)" if name in known_dup and info["dup"] else "") + f"; internal codes {bad}")
names = [r[0] for r in D["Contents"][2][3:] if r[0]]
say(set(n for n in names if n.startswith("Fig")) == set(D) - {"Contents"}, "source data Contents lists every panel sheet")
d = D["Fig2B"][1]
say(((d.listed_called == 79) & (d.listed_total == 108)).any(), "Fig2B: 79 of 108 present")
d = D["Fig8E"][1]
say(len(d) == 160 and set(d.query_donors) == {27} and set(d.query_cells) == {19757} and "27 donors, 19,757 cells" in D["Fig8E"][0],
    "Fig8E: 160 rows; query 27 donors, 19,757 cells, stated in the title")
d = D["Fig6B"][1]
q = d[(d.configuration == "Expression, 5,000 genes, 50 PCs")].set_index(["cohort", "encoder"]).minus_masked_pp
say(round(q.loc[("blood", "scGPT")], 1) == -2.2 and round(q.loc[("lung", "scGPT")], 1) == 3.5, "Fig6B: scGPT minus masked 5,000-gene baseline -2.2 (blood), +3.5 (lung)")
cont = {r[0]: r for r in D["Contents"][2][3:] if r[0]}
ph = {k for k, r in cont.items() if isinstance(r[6], str) and r[6] != "none"}
say({"Fig6B", "Fig6E", "Fig8F"} <= ph and "Fig8E" not in ph, f"source data Contents: post hoc content flagged for 6B, 6E, 8F and not for 8E ({len(ph)} sheets flagged)")

# ----------------------------------------------------------------------------- no paths or internal names anywhere a reader looks
for wbname in ("Supplementary_Tables_S1-S6.xlsx", "Source_Data.xlsx"):
    wb = openpyxl.load_workbook(OUT / wbname, read_only=True)
    hits = sorted({f"{ws.title}: {m.group(0)}" for ws in wb.worksheets for row in ws.iter_rows(values_only=True) for v in row
                   if isinstance(v, str) for m in [PATHY.search(v)] if m})
    say(not hits, f"{wbname}: no file paths, workstream folders or build notes in any cell, Contents included ({hits[:8]})")
d = D["Fig2D"][1]
say("default_call" in d.columns and "original" not in str(D["Fig2B"][0]), "Fig2B/Fig2D: the cutoff setting is called 'default'")

(LOGS / "CHECK_REPORT.txt").write_text("\n".join(out) + f"\n\n{len(out) - len(fails)} checks passed, {len(fails)} failed\n")
print("\n".join(o for o in out if o.startswith("FAIL") or "rows x" not in o and "same shape" not in o))
print(f"{len(out) - len(fails)} checks passed, {len(fails)} failed")
sys.exit(1 if fails else 0)
