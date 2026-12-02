"""F04 - coverage of documented training inventories at cell/donor level (PROTOCOL.md F-v1).
Run only after PROTOCOL_FREEZE.json exists. Metadata only."""
import os, sys, json, re, math, collections
os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import pandas as pd
import pyarrow.parquet as pq

assert os.path.exists(F + "/PROTOCOL_FREEZE.json"), "protocol not frozen"
fz = json.load(open(F + "/PROTOCOL_FREEZE.json"))
assert sha256_file(F + "/PROTOCOL.md") == fz["sha256"], "PROTOCOL.md differs from frozen hash"
RES = F + "/results"
os.makedirs(RES, exist_ok=True)
log = lambda *a: print(utcnow(), *a, flush=True)

T = {"scCello": "2023-07-25", "UCE33L": "2023-07-10"}
TENX = {"10x 5' v1", "10x 5' v2", "10x 3' v1", "10x 3' v2", "10x 3' v3",
        "10x 3' transcription profiling", "10x 5' transcription profiling"}
CANCER = re.compile(r"cancer|carcinoma|tumou?r|neoplas|leuk(a)?emia|lymphoma|melanoma|glioma|glioblastoma|sarcoma|"
                    r"myeloma|blastoma|malignan|metasta", re.I)
HLCA_FULL = "9f222629-9e39-47d0-b83f-e08d610c7479"
HLCA_CORE = "066943a2-fdac-4b29-b348-40cede398e4e"
NA = ""


def ratio(a, b):
    if a is None or b is None or a == NA or b == NA:
        return NA
    if b == 0:
        return NA
    return a / b


def cls(f, n=None):
    if f == NA:
        return "NO_DENOMINATOR"
    if n == 0 or f == 0:
        return "ABSENT"
    if f > 1:
        return "OVER_100"
    if f >= 0.95:
        return "FULL"
    if f >= 0.50:
        return "HIGH_PARTIAL"
    if f >= 0.05:
        return "PARTIAL_BELOW_50"
    return "MINIMAL"


def quant(xs, q):
    xs = sorted(xs)
    if not xs:
        return NA
    pos = (len(xs) - 1) * q
    lo = int(math.floor(pos)); hi = int(math.ceil(pos))
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


# ---------------------------------------------------------------- corpus side
sc_rows = read_tsv(SCCELLO_DS)
sc = {}
sc_null = [r for r in sc_rows if r["dataset_id_is_null"] != "False"]
for r in sc_rows:
    if r["dataset_id_is_null"] == "False":
        sc[r["cell_dataset_id"]] = dict(n=int(r["rows"]), donors_decl=int(r["nonnull_local_donor_categories"]),
                                        null_donor_rows=int(r["null_donor_rows"]))
sc_don = collections.defaultdict(list)
sc_don_null = 0
for r in read_tsv(SCCELLO_DONOR):
    if r["dataset_id_is_null"] != "False":
        continue
    if r["donor_id_is_null"] == "False":
        sc_don[r["cell_dataset_id"]].append(int(r["rows"]))
    else:
        sc_don_null += int(r["rows"])
for d in sc:
    sc[d]["donors"] = len([x for x in sc_don[d] if x > 0])
    assert sc[d]["donors"] == sc[d]["donors_decl"], d
    assert sum(sc_don[d]) + sc[d]["null_donor_rows"] == sc[d]["n"], d
log("scCello datasets", len(sc), "rows", sum(v["n"] for v in sc.values()), "donor categories",
    sum(v["donors"] for v in sc.values()), "null-dataset rows", len(sc_null))

uce_all = read_tsv(UCE_INV, ",")
uce = {}
uce_noncxg = []
for r in uce_all:
    if r["From CZI Cell X Gene Census"] == "yes":
        uce[r["Dataset (CxG ID)"]] = dict(n=int(float(r["num_cells"])), species=r["species"], n_genes=r["num_genes"],
                                          title=r["CZI Cell X Gene Dataset Title"])
    else:
        uce_noncxg.append(r)
log("UCE CxG rows", len(uce), "cells", sum(v["n"] for v in uce.values()), "non-CxG rows", len(uce_noncxg),
    "cells", sum(int(float(r["num_cells"])) for r in uce_noncxg))

# ---------------------------------------------------------------- Census 2023-07-25
CD = F + "/data/census_2023-07-25"
def load_groups(org):
    df = pd.read_csv(CD + "/obs_group_counts_%s.tsv" % org, sep="\t", dtype=str, keep_default_na=False)
    df["n_cells"] = df["n_cells"].astype("int64")
    df["prim"] = df["is_primary_data"].str.lower() == "true"
    df["tenx"] = df["assay"].isin(TENX)
    df["cancer"] = df["disease"].map(lambda s: bool(CANCER.search(s)))
    df["E2"] = df["prim"] & df["tenx"]
    df["E3"] = df["E2"] & ~df["cancer"]
    return df
gh = load_groups("homo_sapiens"); gm = load_groups("mus_musculus")
assert int(gh.n_cells.sum()) == 56400873 and int(gm.n_cells.sum()) == 5255245

def per_dataset(df):
    out = {}
    for d, g in df.groupby("dataset_id", sort=False):
        o = dict(N_all=int(g.n_cells.sum()), N_prim=int(g.n_cells[g.prim].sum()),
                 N_E2=int(g.n_cells[g.E2].sum()), N_E3=int(g.n_cells[g.E3].sum()),
                 N_prim_non10x=int(g.n_cells[g.prim & ~g.tenx].sum()),
                 N_E2_cancer=int(g.n_cells[g.E2 & g.cancer].sum()),
                 G_all=g.donor_id.nunique(), G_prim=g.donor_id[g.prim].nunique(),
                 G_E2=g.donor_id[g.E2].nunique(), G_E3=g.donor_id[g.E3].nunique(),
                 donors_all=set(g.donor_id),
                 unknown_donor_label=";".join(sorted(x for x in set(g.donor_id) if re.search(r"unknown|pool|^na$|^nan$", x, re.I)))[:120],
                 assays_prim_non10x=";".join(sorted(set(g.assay[g.prim & ~g.tenx])))[:200],
                 cancer_labels=";".join(sorted(set(g.disease[g.E2 & g.cancer])))[:200])
        out[d] = o
    return out
H = per_dataset(gh); M = per_dataset(gm)
cds = pd.read_csv(CD + "/census_info_datasets.tsv", sep="\t", dtype=str, keep_default_na=False)
CEN = {r.dataset_id: dict(collection_id=r.collection_id, collection_doi=r.collection_doi, title=r.dataset_title,
                          collection_name=r.collection_name, total=int(r.dataset_total_cell_count)) for r in cds.itertuples()}
assert set(H) | set(M) <= set(CEN), "obs dataset ids not in census datasets table"
log("census datasets", len(CEN), "human", len(H), "mouse", len(M))

# ---------------------------------------------------------------- Discover (current + versions)
cur = {d["dataset_id"]: d for d in json.load(open(F + "/data/raw/discover/datasets_all.json"))}
VERS = {}
vdir = F + "/data/raw/discover/versions"
for fn in os.listdir(vdir):
    if fn.endswith(".json"):
        try:
            VERS[fn[:-5]] = json.load(open(vdir + "/" + fn))
        except Exception as e:
            log("bad versions file", fn, e)

def ver_at(d, t):
    """latest version with published_at (UTC date) <= t; plus first version date and count"""
    vs = [v for v in VERS.get(d, []) if v.get("published_at")]
    if not vs:
        return None, NA, 0
    vs = sorted(vs, key=lambda v: v["published_at"])
    first = vs[0]["published_at"][:10]
    ok = [v for v in vs if v["published_at"][:10] <= t]
    return (ok[-1] if ok else None), first, len(vs)

def any_version_between(d, a, b):
    return any(a < v["published_at"][:10] <= b for v in VERS.get(d, []) if v.get("published_at"))

# ---------------------------------------------------------------- families (workstream A)
snap = json.load(open(SNAPSHOT))
snap_col = {c["collection_id"]: c for c in snap}
snap_ds2col = {d["dataset_id"]: c["collection_id"] for c in snap for d in c["datasets"]}
snap_ds_org = {d["dataset_id"]: ";".join(sorted(o["label"] for o in d["organism"])) for c in snap for d in c["datasets"]}
truth = read_tsv(TRUTH)
col2fam = {}
fam = {}
for r in truth:
    cs = [c.strip() for c in r["collection_ids"].split(";") if c.strip()]
    fam[r["family_id"]] = dict(row=r, cols=cs)
    for c in cs:
        col2fam[c] = r["family_id"]

def family_of(d):
    """snapshot membership first (workstream A's unit), then Census collection"""
    c = snap_ds2col.get(d)
    if c and c in col2fam:
        return col2fam[c], "snapshot"
    c2 = CEN.get(d, {}).get("collection_id")
    if c2 and c2 in col2fam:
        return col2fam[c2], "census_collection"
    return NA, "none"

# ---------------------------------------------------------------- dataset-level tables
def dataset_row(model, d, n, donors=None):
    t = T[model]
    h = H.get(d); m = M.get(d)
    r = collections.OrderedDict(model=model, dataset_id=d, n_corpus=n)
    if model == "scCello":
        r["donors_corpus"] = donors
    fid, how = family_of(d)
    r["family_id"] = fid; r["family_assignment"] = how
    r["family_label_A"] = fam[fid]["row"][model + "_label"] if fid else NA
    r["in_snapshot_20261102"] = d in snap_ds2col
    r["in_census_20230725"] = d in CEN
    r["census_collection_id"] = CEN.get(d, {}).get("collection_id", NA)
    r["census_collection_doi"] = CEN.get(d, {}).get("collection_doi", NA)
    r["title"] = (CEN.get(d, {}).get("title") or (cur.get(d) or {}).get("title") or "")[:150]
    r["H_all"] = h["N_all"] if h else (0 if d in CEN else NA)
    r["M_all"] = m["N_all"] if m else (0 if d in CEN else NA)
    for k in ["N_prim", "N_E2", "N_E3", "N_prim_non10x", "N_E2_cancer", "G_all", "G_prim", "G_E2", "G_E3"]:
        r["H_" + k] = h[k] if h else (0 if d in CEN else NA)
    r["M_N_prim"] = m["N_prim"] if m else (0 if d in CEN else NA)
    r["census_dataset_total_cell_count"] = CEN.get(d, {}).get("total", NA)
    # model-specific release denominators
    if d in CEN:
        if model == "scCello":
            N_all, N_prim = r["H_all"], r["H_N_prim"]
        else:
            N_all, N_prim = r["H_all"] + r["M_all"], r["H_N_prim"] + r["M_N_prim"]
    else:
        N_all = N_prim = NA
    r["N_all_release"] = N_all; r["N_prim_release"] = N_prim
    v, first, nv = ver_at(d, t)
    r["n_versions"] = nv; r["first_version_date"] = first
    r["version_at_cutoff_date"] = v["published_at"][:10] if v else NA
    r["version_at_cutoff_id"] = v["dataset_version_id"] if v else NA
    r["N_ver"] = v["cell_count"] if v and v.get("cell_count") is not None else NA
    r["P_ver"] = v["primary_cell_count"] if v and v.get("primary_cell_count") is not None else NA
    r["G_ver"] = len(v["donor_id"]) if v and v.get("donor_id") is not None else NA
    c = cur.get(d)
    r["in_current_discover"] = c is not None
    r["N_cur"] = c["cell_count"] if c and c.get("cell_count") is not None else NA
    r["P_cur"] = c["primary_cell_count"] if c and c.get("primary_cell_count") is not None else NA
    r["G_cur"] = len(c["donor_id"]) if c and c.get("donor_id") is not None else NA
    r["current_version_date"] = c["published_at"][:10] if c and c.get("published_at") else NA
    r["current_organism"] = ";".join(sorted(o["label"] for o in c["organism"])) if c else NA
    # headline denominator hierarchy
    if N_all != NA and N_all > 0:
        den, src = N_all, "census_2023-07-25"
    elif r["N_ver"] != NA:
        den, src = r["N_ver"], "discover_version_at_cutoff"
    elif r["N_cur"] != NA:
        den, src = r["N_cur"], "discover_current"
    else:
        den, src = NA, "NON_JOINING"
    r["denominator_release"] = den; r["denominator_source"] = src
    r["f_release"] = ratio(n, den)
    r["f_prim"] = ratio(n, N_prim)
    if model == "scCello":
        r["f_E2"] = ratio(n, r["H_N_E2"]); r["f_E3"] = ratio(n, r["H_N_E3"])
        r["residual_E2_minus_n"] = (r["H_N_E2"] - n) if r["H_N_E2"] != NA else NA
        r["residual_E3_minus_n"] = (r["H_N_E3"] - n) if r["H_N_E3"] != NA else NA
    else:
        r["residual_prim_minus_n"] = (N_prim - n) if N_prim != NA else NA
    r["f_ver"] = ratio(n, r["N_ver"]); r["f_cur"] = ratio(n, r["N_cur"]); r["f_pcur"] = ratio(n, r["P_cur"])
    if model == "scCello":
        r["g_release"] = ratio(donors, r["H_G_all"]); r["g_E2"] = ratio(donors, r["H_G_E2"])
        r["g_E3"] = ratio(donors, r["H_G_E3"]); r["g_cur"] = ratio(donors, r["G_cur"])
        r["class_g_release"] = cls(r["g_release"]); r["class_g_E2"] = cls(r["g_E2"])
    r["class_release"] = cls(r["f_release"]); r["class_prim"] = cls(r["f_prim"]); r["class_cur"] = cls(r["f_cur"])
    if model == "scCello":
        r["class_E2"] = cls(r["f_E2"]); r["class_E3"] = cls(r["f_E3"])
    r["exact_release"] = (den != NA and n == den); r["exact_prim"] = (N_prim != NA and n == N_prim)
    if model == "scCello":
        r["exact_E2"] = (r["H_N_E2"] != NA and n == r["H_N_E2"]); r["exact_E3"] = (r["H_N_E3"] != NA and n == r["H_N_E3"])
    fl = []
    if d not in CEN: fl.append("ID_NOT_IN_CENSUS_RELEASE")
    if c is None: fl.append("NOT_IN_CURRENT_DISCOVER")
    if nv == 0: fl.append("VERSION_HISTORY_UNAVAILABLE")
    elif v is None: fl.append("FIRST_VERSION_AFTER_CUTOFF")
    if r["N_cur"] != NA and r["N_ver"] != NA and r["N_cur"] != r["N_ver"]: fl.append("CELLCOUNT_CHANGED_SINCE_CUTOFF")
    if N_all != NA and r["N_ver"] != NA and N_all != r["N_ver"]: fl.append("CENSUS_VS_DISCOVER_DIFF")
    if r["P_cur"] != NA and N_prim != NA and r["P_cur"] != N_prim: fl.append("PRIMARY_FLAG_CHANGED")
    if model == "UCE33L" and any_version_between(d, "2023-07-10", "2023-07-25"): fl.append("REVISED_BETWEEN_0710_AND_0725")
    if r["f_release"] != NA and r["f_release"] > 1: fl.append("OVER_100")
    if model == "scCello" and r["H_N_E2"] != NA and n > r["H_N_E2"]: fl.append("EXCEEDS_DOCUMENTED_ELIGIBLE")
    if model == "UCE33L" and N_prim != NA and n > N_prim: fl.append("EXCEEDS_PRIMARY")
    if h and h["unknown_donor_label"]: fl.append("UNKNOWN_OR_POOLED_DONOR_LABEL")
    if model == "UCE33L": r["species_inventory"] = uce[d]["species"]
    r["assays_primary_non10x"] = h["assays_prim_non10x"] if h else NA
    r["cancer_rule_labels"] = h["cancer_labels"] if h else NA
    r["flags"] = ";".join(fl)
    return r

DS = {"scCello": [dataset_row("scCello", d, v["n"], v["donors"]) for d, v in sorted(sc.items())],
      "UCE33L": [dataset_row("UCE33L", d, v["n"]) for d, v in sorted(uce.items())]}
for mname, fn in [("scCello", "dataset_coverage_scCello.tsv"), ("UCE33L", "dataset_coverage_UCE.tsv")]:
    write_tsv(RES + "/" + fn, DS[mname], list(DS[mname][0].keys()))
DSI = {m: {r["dataset_id"]: r for r in rows} for m, rows in DS.items()}
log("dataset tables written")

# ---------------------------------------------------------------- study level
def first_version_date(d):
    return ver_at(d, "9999")[1]

study_rows = []; absent_rows = []
for model in ["scCello", "UCE33L"]:
    t = T[model]
    corpus = sc if model == "scCello" else uce
    fam_listed = collections.defaultdict(list)
    for d in corpus:
        fid, _ = family_of(d)
        fam_listed[fid].append(d)
    for fid, fr in sorted(fam.items()):
        lab = fr["row"][model + "_label"]
        listed = fam_listed.get(fid, [])
        if lab != "POSITIVE":
            if listed:
                log("FINDING: listed dataset(s) in a family not labelled POSITIVE by workstream A", model, fid, lab, listed)
            continue
        cols = set(fr["cols"])
        s_snap = set(d for d, c in snap_ds2col.items() if c in cols)
        s_cen = set(d for d, v in CEN.items() if v["collection_id"] in cols) | (s_snap & set(CEN))
        s_rel = s_cen | set(listed)
        num = sum(corpus[d]["n"] for d in listed)
        D_all = D_prim = D_E2 = D_E3 = 0; Dm = 0; fallback = []
        G_pairs = 0; G_E2_pairs = 0; G_E3_pairs = 0; donors_union = set()
        for d in s_rel:
            if d in CEN:
                h = H.get(d); m = M.get(d)
                ha = h["N_all"] if h else 0; hp = h["N_prim"] if h else 0
                ma = m["N_all"] if m else 0; mp = m["N_prim"] if m else 0
                if model == "scCello":
                    D_all += ha; D_prim += hp
                else:
                    D_all += ha + ma; D_prim += hp + mp
                Dm += ma
                if h:
                    D_E2 += h["N_E2"]; D_E3 += h["N_E3"]
                    G_pairs += h["G_all"]; G_E2_pairs += h["G_E2"]; G_E3_pairs += h["G_E3"]; donors_union |= h["donors_all"]
            else:
                rr = DSI[model][d]
                if rr["denominator_release"] != NA:
                    D_all += rr["denominator_release"]
                fallback.append(d)
        D_cur = 0; cur_missing = 0
        for d in s_snap:
            c = cur.get(d)
            if c and c.get("cell_count") is not None:
                D_cur += c["cell_count"]
            else:
                cur_missing += 1
        # absent datasets
        reasons = collections.Counter()
        for d in sorted(s_rel - set(listed)):
            h = H.get(d); m = M.get(d)
            if model == "scCello":
                if not h: reason = "NON_HUMAN"
                elif h["N_prim"] == 0: reason = "NO_PRIMARY_ROWS"
                elif h["N_E2"] == 0: reason = "NO_10X_PRIMARY_ROWS"
                elif h["N_E3"] == 0: reason = "ONLY_CANCER_BY_RULE"
                else: reason = "ELIGIBLE_BUT_ABSENT"
            else:
                p = (h["N_prim"] if h else 0) + (m["N_prim"] if m else 0)
                reason = "NO_PRIMARY_ROWS" if p == 0 else "PRIMARY_BUT_ABSENT"
            reasons["release:" + reason] += 1
            absent_rows.append(dict(model=model, family_id=fid, dataset_id=d, scope="in_census_2023-07-25", reason=reason,
                                    H_all=h["N_all"] if h else 0, H_prim=h["N_prim"] if h else 0,
                                    H_E2=h["N_E2"] if h else 0, H_E3=h["N_E3"] if h else 0,
                                    M_all=m["N_all"] if m else 0, M_prim=m["N_prim"] if m else 0,
                                    first_version_date=first_version_date(d), in_snapshot=d in s_snap,
                                    assays_primary_non10x=h["assays_prim_non10x"] if h else NA,
                                    title=CEN[d]["title"][:120]))
        for d in sorted(s_snap - s_rel):
            fv = first_version_date(d)
            if fv == NA: reason = "VERSION_HISTORY_UNAVAILABLE"
            elif fv > t: reason = "FIRST_PUBLISHED_AFTER_CUTOFF"
            else: reason = "BEFORE_CUTOFF_NOT_IN_CENSUS_RELEASE"
            reasons["snapshot_only:" + reason] += 1
            c = cur.get(d) or {}
            absent_rows.append(dict(model=model, family_id=fid, dataset_id=d, scope="snapshot_2026-11-02_only", reason=reason,
                                    first_version_date=fv, in_snapshot=True, N_cur=c.get("cell_count", NA),
                                    current_organism=snap_ds_org.get(d, NA),
                                    current_assay=";".join(sorted(a["label"] for a in c.get("assay", [])))[:120] if c else NA,
                                    title=(c.get("title") or "")[:120]))
        donors_corpus = sum(sc[d]["donors"] for d in listed) if model == "scCello" else NA
        r = collections.OrderedDict(
            model=model, family_id=fid, doi=fr["row"]["doi"], collection_ids=";".join(fr["cols"]),
            collection_names=fr["row"]["collection_names"][:150],
            n_listed_datasets=len(listed), numerator_cells=num,
            n_datasets_release=len(s_rel), n_listed_in_release=len(set(listed) & s_rel),
            n_absent_release=len(s_rel - set(listed)),
            n_datasets_snapshot=len(s_snap), n_listed_in_snapshot=len(set(listed) & s_snap),
            n_absent_snapshot=len(s_snap - set(listed)),
            n_snapshot_only=len(s_snap - s_rel), n_release_not_in_snapshot=len(s_rel - s_snap),
            D_all=D_all, D_prim=D_prim, D_E2=D_E2 if model == "scCello" else NA, D_E3=D_E3 if model == "scCello" else NA,
            mouse_rows_release=Dm, D_cur=D_cur, n_snapshot_datasets_missing_current_count=cur_missing,
            F_all=ratio(num, D_all), F_prim=ratio(num, D_prim),
            F_E2=ratio(num, D_E2) if model == "scCello" else NA, F_E3=ratio(num, D_E3) if model == "scCello" else NA,
            F_cur=ratio(num, D_cur),
            donors_corpus_pairs=donors_corpus, G_all_pairs=G_pairs if model == "scCello" else NA,
            G_E2_pairs=G_E2_pairs if model == "scCello" else NA, G_E3_pairs=G_E3_pairs if model == "scCello" else NA,
            G_distinct_strings_release=len(donors_union) if model == "scCello" else NA,
            Gf_all=ratio(donors_corpus, G_pairs) if model == "scCello" else NA,
            Gf_E2=ratio(donors_corpus, G_E2_pairs) if model == "scCello" else NA,
            Gf_E3=ratio(donors_corpus, G_E3_pairs) if model == "scCello" else NA,
            absent_reasons=json.dumps(dict(sorted(reasons.items()))),
            fallback_denominator_datasets=";".join(sorted(fallback)),
            flags=";".join((["DENOM_ZERO_PRIM"] if D_prim == 0 else []) + (["FALLBACK_DENOMINATOR"] if fallback else [])))
        r["class_F_all"] = cls(r["F_all"]); r["class_F_prim"] = cls(r["F_prim"]); r["class_F_cur"] = cls(r["F_cur"])
        if model == "scCello":
            r["class_F_E2"] = cls(r["F_E2"]); r["class_F_E3"] = cls(r["F_E3"]); r["class_Gf_all"] = cls(r["Gf_all"]); r["class_Gf_E2"] = cls(r["Gf_E2"])
        study_rows.append(r)
    orphan = fam_listed.get(NA, [])
    log(model, "listed datasets outside any in-scope family:", len(orphan), "cells", sum(corpus[d]["n"] for d in orphan))
    pos_fams = set(r["family_id"] for r in study_rows if r["model"] == model)
    if set(k for k in fam_listed if k != NA) != pos_fams:
        log("FINDING: families with listed datasets differ from workstream A POSITIVE set", model, sorted(set(k for k in fam_listed if k != NA) ^ pos_fams))

cols_s = []
for r in study_rows:
    for k in r:
        if k not in cols_s: cols_s.append(k)
write_tsv(RES + "/study_coverage.tsv", study_rows, cols_s)
cols_a = ["model", "family_id", "dataset_id", "scope", "reason", "H_all", "H_prim", "H_E2", "H_E3", "M_all", "M_prim", "N_cur",
          "first_version_date", "in_snapshot", "current_organism", "current_assay", "assays_primary_non10x", "title"]
write_tsv(RES + "/study_absent_datasets.tsv", absent_rows, cols_a)
log("study tables written", len(study_rows), "absent rows", len(absent_rows))

# ---------------------------------------------------------------- distributions
dist = []
def add_dist(model, level, metric, rows, key, numk, denk, subset="all"):
    vals = [(r[key], r) for r in rows if r.get(key, NA) != NA]
    xs = [v for v, _ in vals]
    if not xs:
        return
    cc = collections.Counter(cls(v) for v in xs)
    pooled = NA
    if numk and denk:
        a = sum(r[numk] for _, r in vals if r.get(denk, NA) != NA); b = sum(r[denk] for _, r in vals if r.get(denk, NA) != NA)
        pooled = ratio(a, b)
    n = len(xs)
    d = collections.OrderedDict(model=model, level=level, metric=metric, subset=subset, n_units=n,
                                n_units_without_value=len(rows) - n,
                                min=min(xs), q1=quant(xs, .25), median=quant(xs, .5), q3=quant(xs, .75), max=max(xs),
                                mean=sum(xs) / n, pooled_ratio=pooled)
    for c in ["OVER_100", "FULL", "HIGH_PARTIAL", "PARTIAL_BELOW_50", "MINIMAL"]:
        d["n_" + c] = cc.get(c, 0)
    d["n_exact_1"] = sum(1 for v in xs if v == 1)
    d["share_full_incl_over100"] = (cc.get("FULL", 0) + cc.get("OVER_100", 0)) / n
    d["share_high_partial"] = cc.get("HIGH_PARTIAL", 0) / n
    d["share_below_50"] = (cc.get("PARTIAL_BELOW_50", 0) + cc.get("MINIMAL", 0)) / n
    d["share_minimal"] = cc.get("MINIMAL", 0) / n
    dist.append(d)

for model in ["scCello", "UCE33L"]:
    rows = DS[model]
    add_dist(model, "dataset", "f_release (HEADLINE: corpus cells / deposited rows, release-matched)", rows, "f_release", "n_corpus", "denominator_release")
    add_dist(model, "dataset", "f_release", [r for r in rows if r["denominator_source"] == "census_2023-07-25"], "f_release", "n_corpus", "denominator_release", "census-denominator rows only")
    add_dist(model, "dataset", "f_prim (corpus cells / primary rows of the release)", rows, "f_prim", "n_corpus", "N_prim_release")
    add_dist(model, "dataset", "f_ver (corpus cells / Discover version at stated cutoff)", rows, "f_ver", "n_corpus", "N_ver")
    add_dist(model, "dataset", "f_cur (corpus cells / current deposit 2026-11-29)", rows, "f_cur", "n_corpus", "N_cur")
    add_dist(model, "dataset", "f_pcur (corpus cells / current primary cells)", rows, "f_pcur", "n_corpus", "P_cur")
    if model == "scCello":
        add_dist(model, "dataset", "f_E2 (corpus cells / rows passing released-code filter)", rows, "f_E2", "n_corpus", "H_N_E2")
        add_dist(model, "dataset", "f_E3 (as f_E2, minus cancer keyword rule; assumption)", rows, "f_E3", "n_corpus", "H_N_E3")
        add_dist(model, "dataset", "g_release (HEADLINE donors: corpus donor categories / donors of deposited rows)", rows, "g_release", "donors_corpus", "H_G_all")
        add_dist(model, "dataset", "g_E2 (corpus donor categories / donors with rows passing released-code filter)", rows, "g_E2", "donors_corpus", "H_G_E2")
        add_dist(model, "dataset", "g_E3", rows, "g_E3", "donors_corpus", "H_G_E3")
        add_dist(model, "dataset", "g_cur (corpus donor categories / donors of current deposit)", rows, "g_cur", "donors_corpus", "G_cur")
    srows = [r for r in study_rows if r["model"] == model]
    add_dist(model, "study", "F_all (HEADLINE: corpus cells / deposited rows of the study, release-matched)", srows, "F_all", "numerator_cells", "D_all")
    add_dist(model, "study", "F_prim (CO-PRIMARY: corpus cells / primary rows of the study)", srows, "F_prim", "numerator_cells", "D_prim")
    add_dist(model, "study", "F_cur (corpus cells / study as deposited today)", srows, "F_cur", "numerator_cells", "D_cur")
    if model == "scCello":
        add_dist(model, "study", "F_E2", srows, "F_E2", "numerator_cells", "D_E2")
        add_dist(model, "study", "F_E3 (assumption)", srows, "F_E3", "numerator_cells", "D_E3")
        add_dist(model, "study", "Gf_all (HEADLINE donors: corpus dataset-donor pairs / deposited dataset-donor pairs)", srows, "Gf_all", "donors_corpus_pairs", "G_all_pairs")
        add_dist(model, "study", "Gf_E2", srows, "Gf_E2", "donors_corpus_pairs", "G_E2_pairs")
        add_dist(model, "study", "Gf_E3", srows, "Gf_E3", "donors_corpus_pairs", "G_E3_pairs")
write_tsv(RES + "/distribution_summary.tsv", dist, list(dist[0].keys()))

# dataset-presence summary per model
presence = []
for model in ["scCello", "UCE33L"]:
    srows = [r for r in study_rows if r["model"] == model]
    ar = [r for r in absent_rows if r["model"] == model]
    p = collections.OrderedDict(model=model, n_listed_studies=len(srows),
        studies_all_release_datasets_listed=sum(1 for r in srows if r["n_absent_release"] == 0),
        studies_with_absent_release_dataset=sum(1 for r in srows if r["n_absent_release"] > 0),
        release_datasets_total=sum(r["n_datasets_release"] for r in srows),
        release_datasets_listed=sum(r["n_listed_in_release"] for r in srows),
        release_datasets_absent=sum(r["n_absent_release"] for r in srows),
        studies_all_snapshot_datasets_listed=sum(1 for r in srows if r["n_absent_snapshot"] == 0),
        studies_with_absent_snapshot_dataset=sum(1 for r in srows if r["n_absent_snapshot"] > 0),
        snapshot_datasets_total=sum(r["n_datasets_snapshot"] for r in srows),
        snapshot_datasets_listed=sum(r["n_listed_in_snapshot"] for r in srows),
        snapshot_datasets_absent=sum(r["n_absent_snapshot"] for r in srows),
        median_absent_release_per_study=quant([r["n_absent_release"] for r in srows], .5),
        max_absent_release_per_study=max(r["n_absent_release"] for r in srows),
        median_absent_snapshot_per_study=quant([r["n_absent_snapshot"] for r in srows], .5),
        max_absent_snapshot_per_study=max(r["n_absent_snapshot"] for r in srows),
        absent_reason_counts=json.dumps(dict(sorted(collections.Counter(r["scope"] + ":" + r["reason"] for r in ar).items()))))
    presence.append(p)
write_tsv(RES + "/dataset_presence_summary.tsv", presence, list(presence[0].keys()))

# ---------------------------------------------------------------- waterfall
wf = []
rows = [r for r in DS["scCello"] if r["in_census_20230725"]]
tot = lambda k, rs=rows: sum(r[k] for r in rs if r[k] != NA)
steps = [("deposited rows in Census 2023-07-25 (human)", tot("H_all"), "denominator"),
         ("after removing non-primary rows", tot("H_N_prim"), "DOCUMENTED AND RECONSTRUCTED (paper App. B step 1; released code)"),
         ("after keeping the seven 10x assay labels", tot("H_N_E2"), "DOCUMENTED AND RECONSTRUCTED (paper App. B step 2; released code)"),
         ("after cancer keyword rule", tot("H_N_E3"), "DOCUMENTED, RECONSTRUCTED UNDER AN ASSUMPTION (paper App. B step 3; criterion not public)"),
         ("rows in the public corpus", tot("n_corpus"), "observed; residual = OOD hold-outs documented in aggregate (Table 8), not attributable per dataset, plus anything unexplained")]
prev = None
for name, v, status in steps:
    wf.append(dict(model="scCello", scope="267 listed datasets joined to the release (n=%d)" % len(rows), step=name, cells=v,
                   removed_vs_previous=(prev - v) if prev is not None else NA, share_of_deposited=v / steps[0][1], evidential_status=status))
    prev = v
wf.append(dict(model="scCello", scope="same datasets, current deposit (2026-11-29)", step="deposited cells today (N_cur)", cells=tot("N_cur"),
               removed_vs_previous=NA, share_of_deposited=tot("N_cur") / steps[0][1], evidential_status="VERSION DRIFT (Discover version history)"))
wf.append(dict(model="scCello", scope="same datasets, current deposit (2026-11-29)", step="primary cells today (P_cur)", cells=tot("P_cur"),
               removed_vs_previous=NA, share_of_deposited=tot("P_cur") / steps[0][1], evidential_status="VERSION DRIFT (Discover version history)"))
rows = [r for r in DS["UCE33L"] if r["in_census_20230725"]]
steps = [("deposited rows in Census 2023-07-25 (human + mouse; proxy for 2023-07-10)", tot("N_all_release", rows), "denominator"),
         ("after removing non-primary rows", tot("N_prim_release", rows), "DOCUMENTED AND RECONSTRUCTED (paper Methods: primary cells only)"),
         ("cells listed in Supplementary Table 16", tot("n_corpus", rows), "observed; residual = >=200-gene cell filter (documented, not reconstructable from metadata), 15-day release difference, anything unexplained")]
prev = None
for name, v, status in steps:
    wf.append(dict(model="UCE33L", scope="CELLxGENE inventory rows joined to the release (n=%d)" % len(rows), step=name, cells=v,
                   removed_vs_previous=(prev - v) if prev is not None else NA, share_of_deposited=v / steps[0][1], evidential_status=status))
    prev = v
wf.append(dict(model="UCE33L", scope="same datasets, current deposit (2026-11-29)", step="deposited cells today (N_cur)", cells=tot("N_cur", rows),
               removed_vs_previous=NA, share_of_deposited=tot("N_cur", rows) / steps[0][1], evidential_status="VERSION DRIFT"))
wf.append(dict(model="UCE33L", scope="same datasets, current deposit (2026-11-29)", step="primary cells today (P_cur)", cells=tot("P_cur", rows),
               removed_vs_previous=NA, share_of_deposited=tot("P_cur", rows) / steps[0][1], evidential_status="VERSION DRIFT"))
write_tsv(RES + "/waterfall_causes.tsv", wf, ["model", "scope", "step", "cells", "removed_vs_previous", "share_of_deposited", "evidential_status"])

# per-dataset dominant cause (descriptive)
def dominant_cause_sc(r):
    if not r["in_census_20230725"]:
        return "NOT_IN_RELEASE"
    steps = {"non_primary_removed": r["H_all"] - r["H_N_prim"], "non_10x_removed": r["H_N_prim"] - r["H_N_E2"],
             "cancer_rule_removed": r["H_N_E2"] - r["H_N_E3"], "residual_after_documented_filters": r["H_N_E3"] - r["n_corpus"]}
    tot_gap = r["H_all"] - r["n_corpus"]
    if tot_gap == 0:
        return "NONE_EXACT"
    k = max(steps, key=lambda x: steps[x])
    return k
def dominant_cause_uce(r):
    if not r["in_census_20230725"]:
        return "NOT_IN_RELEASE"
    steps = {"non_primary_removed": r["N_all_release"] - r["N_prim_release"], "residual_after_primary_filter": r["N_prim_release"] - r["n_corpus"]}
    if r["N_all_release"] - r["n_corpus"] == 0:
        return "NONE_EXACT"
    return max(steps, key=lambda x: steps[x])
cause_rows = []
for model, fn in [("scCello", dominant_cause_sc), ("UCE33L", dominant_cause_uce)]:
    for cl in ["FULL", "OVER_100", "HIGH_PARTIAL", "PARTIAL_BELOW_50", "MINIMAL"]:
        rs = [r for r in DS[model] if r["class_release"] == cl]
        cc = collections.Counter(fn(r) for r in rs)
        for k, v in sorted(cc.items()):
            cause_rows.append(dict(model=model, class_release=cl, largest_gap_component=k, n_datasets=v))
write_tsv(RES + "/dataset_largest_gap_component.tsv", cause_rows, ["model", "class_release", "largest_gap_component", "n_datasets"])

# ---------------------------------------------------------------- reconstruction checks
rc = []
h_E2_ds = [d for d, v in H.items() if v["N_E2"] > 0]
h_E3_ds = [d for d, v in H.items() if v["N_E3"] > 0]
def add_rc(name, obs, doc, note=""):
    rc.append(dict(check=name, reconstructed_or_observed=obs, documented=doc, difference=(obs - doc) if isinstance(doc, (int, float)) else NA, note=note))
add_rc("human datasets in Census 2023-07-25 with >=1 row passing the released-code filter (N_E2>0)", len(h_E2_ds), 291, "paper App. B: 'We focused on 291 datasets for human scRNA-seq'")
add_rc("... of which also pass the cancer keyword rule (N_E3>0)", len(h_E3_ds), 267, "paper Table 8: 267 batches in pre-training data; corpus has 267 dataset IDs")
add_rc("corpus dataset IDs that have N_E2>0 in the release", len(set(sc) & set(h_E2_ds)), 267)
add_rc("corpus dataset IDs that have N_E3>0 in the release", len(set(sc) & set(h_E3_ds)), 267)
add_rc("release datasets with N_E2>0 that are NOT in the corpus", len(set(h_E2_ds) - set(sc)), 291 - 267)
add_rc("release datasets with N_E3>0 that are NOT in the corpus", len(set(h_E3_ds) - set(sc)), NA)
add_rc("sum N_E2 over all human release datasets", sum(H[d]["N_E2"] for d in h_E2_ds), 28966031, "documented value is an UPPER bound: 22,316,072 + six OOD sets if disjoint")
add_rc("sum N_E3 over all human release datasets", sum(H[d]["N_E3"] for d in h_E3_ds), 28966031, "same upper bound")
add_rc("sum N_E2 over corpus datasets", sum(H[d]["N_E2"] for d in sc if d in H), 28966031, "same upper bound")
add_rc("sum N_E3 over corpus datasets", sum(H[d]["N_E3"] for d in sc if d in H), 28966031, "same upper bound")
add_rc("corpus rows", sum(v["n"] for v in sc.values()), 22316072, "Table 8: 22,293,755 pre-training + 22,317 ID")
add_rc("dataset-donor pairs with N_E2>0, all human release datasets", sum(H[d]["G_E2"] for d in h_E2_ds), 5153, "Table 8 total donors (definition of donor in the paper not stated)")
add_rc("dataset-donor pairs with N_E3>0, all human release datasets", sum(H[d]["G_E3"] for d in h_E3_ds), 5153)
add_rc("dataset-donor pairs with N_E3>0, corpus datasets", sum(H[d]["G_E3"] for d in sc if d in H), 5153)
add_rc("corpus dataset-local donor categories", sum(v["donors"] for v in sc.values()), 4103, "Table 8 pre-training donors")
add_rc("UCE: sum num_cells over CELLxGENE rows", sum(v["n"] for v in uce.values()), 33900000, "paper: 33.9 million cells and 285 datasets (rounded)")
add_rc("UCE: sum num_cells over non-CELLxGENE rows", sum(int(float(r["num_cells"])) for r in uce_noncxg), 2300000, "paper: 2.3 million cells from 28 datasets (rounded)")
add_rc("UCE: sum primary rows (release, human+mouse) over its CELLxGENE IDs", sum(r["N_prim_release"] for r in DS["UCE33L"] if r["N_prim_release"] != NA), NA)
add_rc("UCE: CELLxGENE IDs with primary rows = 0 in the release", sum(1 for r in DS["UCE33L"] if r["N_prim_release"] == 0), 0)
add_rc("release datasets (human or mouse) with >=1 primary row", sum(1 for d in CEN if (H.get(d, {}).get("N_prim", 0) + M.get(d, {}).get("N_prim", 0)) > 0), 285, "UCE paper: 285 datasets; selection rule beyond 'primary cells' not stated")
add_rc("release primary rows total (human+mouse)", int(gh.n_cells[gh.prim].sum() + gm.n_cells[gm.prim].sum()), 37447773, "census summary unique_cell_count")
write_tsv(RES + "/reconstruction_checks.tsv", rc, ["check", "reconstructed_or_observed", "documented", "difference", "note"])

# eligible-but-absent release datasets for scCello (whole release, not only listed studies)
eb = []
for d in sorted(set(h_E2_ds) - set(sc)):
    h = H[d]
    eb.append(dict(dataset_id=d, family_id=family_of(d)[0], H_all=h["N_all"], H_prim=h["N_prim"], H_E2=h["N_E2"], H_E3=h["N_E3"],
                   G_E2=h["G_E2"], cancer_rule_labels=h["cancer_labels"], title=CEN[d]["title"][:120], collection_name=CEN[d]["collection_name"][:120]))
write_tsv(RES + "/sccello_release_eligible_but_absent_datasets.tsv", eb, ["dataset_id", "family_id", "H_all", "H_prim", "H_E2", "H_E3", "G_E2", "cancer_rule_labels", "title", "collection_name"])

# ---------------------------------------------------------------- version drift + nonjoining/over100
vd = []
for model in ["scCello", "UCE33L"]:
    for r in DS[model]:
        vd.append(dict(model=model, dataset_id=r["dataset_id"], n_corpus=r["n_corpus"], n_versions=r["n_versions"],
                       first_version_date=r["first_version_date"], version_at_cutoff_date=r["version_at_cutoff_date"],
                       current_version_date=r["current_version_date"], N_census=r["N_all_release"], N_ver=r["N_ver"], N_cur=r["N_cur"],
                       N_prim_census=r["N_prim_release"], P_ver=r["P_ver"], P_cur=r["P_cur"],
                       G_census_human=r["H_G_all"], G_ver=r["G_ver"], G_cur=r["G_cur"], flags=r["flags"]))
write_tsv(RES + "/version_drift.tsv", vd, list(vd[0].keys()))
vsum = []
for model in ["scCello", "UCE33L"]:
    rs = DS[model]
    fc = collections.Counter(f for r in rs for f in r["flags"].split(";") if f)
    for k, v in sorted(fc.items()):
        vsum.append(dict(model=model, flag=k, n_datasets=v, share=v / len(rs)))
write_tsv(RES + "/flag_counts.tsv", vsum, ["model", "flag", "n_datasets", "share"])

nj = []
for model in ["scCello", "UCE33L"]:
    for r in DS[model]:
        fl = r["flags"].split(";")
        issues = [f for f in fl if f in ("ID_NOT_IN_CENSUS_RELEASE", "NOT_IN_CURRENT_DISCOVER", "VERSION_HISTORY_UNAVAILABLE", "FIRST_VERSION_AFTER_CUTOFF",
                                         "OVER_100", "EXCEEDS_DOCUMENTED_ELIGIBLE", "EXCEEDS_PRIMARY")]
        if not issues and r["denominator_source"] == "census_2023-07-25":
            continue
        nj.append(dict(model=model, dataset_id=r["dataset_id"], issue=";".join(issues) or r["denominator_source"], n_corpus=r["n_corpus"],
                       denominator_source=r["denominator_source"], denominator_release=r["denominator_release"], f_release=r["f_release"],
                       N_prim_release=r["N_prim_release"], N_E2=r.get("H_N_E2", NA), N_ver=r["N_ver"], N_cur=r["N_cur"], P_cur=r["P_cur"],
                       first_version_date=r["first_version_date"], version_at_cutoff_date=r["version_at_cutoff_date"],
                       species_inventory=r.get("species_inventory", NA), current_organism=r["current_organism"], title=r["title"], all_flags=r["flags"]))
for r in sc_null:
    nj.append(dict(model="scCello", dataset_id="<null dataset id>", issue="NULL_DATASET_ID_ROWS", n_corpus=r["rows"]))
for r in uce_noncxg:
    nj.append(dict(model="UCE33L", dataset_id=r["Dataset (CxG ID)"], issue="NON_CELLXGENE_INVENTORY_ROW_NO_DEPOSIT_DENOMINATOR",
                   n_corpus=int(float(r["num_cells"])), species_inventory=r["species"], title=(r["Dataset Source if not CXG"] or "")[:150]))
write_tsv(RES + "/nonjoining_and_over100.tsv", nj, ["model", "dataset_id", "issue", "n_corpus", "denominator_source", "denominator_release", "f_release",
                                                      "N_prim_release", "N_E2", "N_ver", "N_cur", "P_cur", "first_version_date", "version_at_cutoff_date",
                                                      "species_inventory", "current_organism", "title", "all_flags"])

# ---------------------------------------------------------------- count fingerprint (exploratory)
def per_donor_counts(d, key):
    g = gh[(gh.dataset_id == d) & gh[key]]
    return g.groupby("donor_id").n_cells.sum().to_dict()

fp_rows = []; fp_match = {}
for d in sorted(sc):
    corp = sorted(sc_don[d])
    res = dict(dataset_id=d, corpus_donor_categories=len(corp), n_corpus=sc[d]["n"])
    for key in ["E2", "E3"]:
        dc = per_donor_counts(d, key) if d in H else {}
        cnt_c = collections.Counter(corp); cnt_r = collections.Counter(dc.values())
        matched = {}
        for donor, e in dc.items():
            if cnt_r[e] == 1 and cnt_c.get(e, 0) == 1:
                matched[donor] = e
        near = sum(1 for donor, e in dc.items() if any(0.9 * e <= c <= e for c in corp))
        res["release_donors_" + key] = len(dc)
        res["exact_count_matched_" + key] = len(matched)
        res["share_corpus_categories_matched_" + key] = ratio(len(matched), len(corp))
        res["cells_in_matched_donors_" + key] = sum(matched.values())
        res["share_corpus_cells_in_matched_donors_" + key] = ratio(sum(matched.values()), sc[d]["n"])
        res["release_donors_with_some_category_within_90_100pct_" + key] = near
        res["multiset_identical_" + key] = (sorted(dc.values()) == corp)
        fp_match[(d, key)] = (matched, dc)
    fp_rows.append(res)
write_tsv(RES + "/donor_count_fingerprint_by_dataset.tsv", fp_rows, list(fp_rows[0].keys()))
fps = []
for key in ["E2", "E3"]:
    tot_cat = sum(r["corpus_donor_categories"] for r in fp_rows); m = sum(r["exact_count_matched_" + key] for r in fp_rows)
    fps.append(dict(tier=key, corpus_donor_categories=tot_cat, exact_count_matched=m, share=m / tot_cat,
                    corpus_cells_in_matched_donors=sum(r["cells_in_matched_donors_" + key] for r in fp_rows),
                    share_of_corpus_cells=sum(r["cells_in_matched_donors_" + key] for r in fp_rows) / sum(r["n_corpus"] for r in fp_rows),
                    datasets_with_identical_multiset=sum(1 for r in fp_rows if r["multiset_identical_" + key]),
                    datasets=len(fp_rows)))
write_tsv(RES + "/donor_count_fingerprint_summary.tsv", fps, list(fps[0].keys()))

# ---------------------------------------------------------------- HLCA breakdown
obs = pq.read_table(HLCA_OBS, columns=["donor_id", "study", "is_primary_data", "assay", "disease", "core_or_extension"]).to_pandas()
obs["donor_id"] = obs["donor_id"].astype(str); obs["study"] = obs["study"].astype(str)
obs["prim_now"] = obs["is_primary_data"].astype(str).str.lower() == "true"
d2s = obs.groupby("donor_id").study.agg(lambda s: sorted(set(s)))
multi = {k: v for k, v in d2s.items() if len(v) > 1}
# AMENDMENT A2 (2026-11-29): a donor_id carried by two studies is kept as its own row instead of being assigned to the first study
donor_study = {k: (v[0] if len(v) == 1 else "<donor shared by " + " + ".join(v) + ">") for k, v in d2s.items()}
now = obs.groupby("study").agg(cells_now=("donor_id", "size"), primary_now=("prim_now", lambda s: int(s.sum())),
                               donors_now=("donor_id", "nunique")).to_dict("index")
core_now = obs[obs.core_or_extension.astype(str) == "core"].groupby("study").size().to_dict()
gf = gh[gh.dataset_id == HLCA_FULL].copy()
gf["study"] = gf.donor_id.map(donor_study).fillna("<donor not in current object>")
unmapped = sorted(set(gf.donor_id[gf.study == "<donor not in current object>"]))
matched_E2, dc_E2 = fp_match[(HLCA_FULL, "E2")]
matched_E3, dc_E3 = fp_match[(HLCA_FULL, "E3")]
n_sc_h = sc[HLCA_FULL]["n"]; n_uce_h = uce[HLCA_FULL]["n"]
tot_E2 = int(gf.n_cells[gf.E2].sum()); tot_E3 = int(gf.n_cells[gf.E3].sum()); tot_prim = int(gf.n_cells[gf.prim].sum())
hl = []
studies = sorted(set(gf.study) | set(now))
for s in studies:
    g = gf[gf.study == s]
    e2 = int(g.n_cells[g.E2].sum()); e3 = int(g.n_cells[g.E3].sum()); pr = int(g.n_cells[g.prim].sum())
    donors_e2 = sorted(set(g.donor_id[g.E2]))
    r = collections.OrderedDict(study=s, cells_now=now.get(s, {}).get("cells_now", 0), core_cells_now=core_now.get(s, 0),
        primary_now=now.get(s, {}).get("primary_now", 0), donors_now=now.get(s, {}).get("donors_now", 0),
        rows_release=int(g.n_cells.sum()), primary_release=pr, E2_release=e2, E3_release=e3,
        primary_non10x_release=int(g.n_cells[g.prim & ~g.tenx].sum()),
        donors_release=g.donor_id.nunique(), donors_primary_release=g.donor_id[g.prim].nunique(), donors_E2_release=len(donors_e2),
        scCello_upper_bound_cells=e2, scCello_lower_bound_cells=max(0, n_sc_h - (tot_E2 - e2)),
        scCello_upper_bound_E3=e3, scCello_lower_bound_E3=max(0, n_sc_h - (tot_E3 - e3)),
        UCE_upper_bound_cells=pr, UCE_lower_bound_cells=max(0, n_uce_h - (tot_prim - pr)),
        donors_exact_count_matched_E2=sum(1 for x in donors_e2 if x in matched_E2),
        cells_in_exact_matched_donors_E2=sum(matched_E2[x] for x in donors_e2 if x in matched_E2),
        donors_exact_count_matched_E3=sum(1 for x in set(g.donor_id[g.E3]) if x in matched_E3),
        cells_in_exact_matched_donors_E3=sum(matched_E3[x] for x in set(g.donor_id[g.E3]) if x in matched_E3))
    hl.append(r)
tot_row = collections.OrderedDict(study="<ALL STUDIES IN OBJECT>")
for k in hl[0]:
    if k != "study" and "bound" not in k:
        tot_row[k] = sum(r[k] for r in hl)
hl.append(tot_row)
write_tsv(RES + "/hlca_study_breakdown.tsv", hl, list(hl[0].keys()))

la = pd.read_csv(LUNG_ASSIGN, dtype=str, keep_default_na=False)
# AMENDMENT A1 (2026-11-29): workstream D took its cells from the HLCA core object, whose donor_id strings carry the token
# "sikkemalisa_001"; the full object uses "sikkemalisa_002" with the same suffix. Map by that token; assert a unique hit.
sel_raw = la.groupby("donor_id").size().to_dict()
sel = {}
all_full_donors = set(obs.donor_id)
for k, v in sel_raw.items():
    k2 = k.replace("sikkemalisa_001_", "sikkemalisa_002_")
    assert k2 in all_full_donors, ("selected donor not found in full object", k)
    sel[k2] = v
assert len(sel) == len(sel_raw)
obs_sel = obs[obs.donor_id.isin(sel)]
sd = []
for donor in sorted(sel):
    g = gf[gf.donor_id == donor]
    o = obs_sel[obs_sel.donor_id == donor]
    e2 = int(g.n_cells[g.E2].sum())
    sd.append(collections.OrderedDict(donor_id=donor, study=donor_study.get(donor, NA), cells_selected_in_workstream_D=sel[donor],
        cells_now=len(o), primary_now=int(o.prim_now.sum()),
        rows_release=int(g.n_cells.sum()), primary_release=int(g.n_cells[g.prim].sum()), E2_release=e2, E3_release=int(g.n_cells[g.E3].sum()),
        assays_release=";".join(sorted(set(g.assay))), diseases_release=";".join(sorted(set(g.disease))),
        exact_count_matched_E2=donor in matched_E2, exact_count_matched_E3=donor in matched_E3,
        n_corpus_categories_with_exactly_E2_count=sum(1 for c in sc_don[HLCA_FULL] if c == e2),
        n_corpus_categories_within_90_100pct_of_E2=sum(1 for c in sc_don[HLCA_FULL] if e2 > 0 and 0.9 * e2 <= c <= e2),
        n_release_donors_with_same_E2_count=sum(1 for v in dc_E2.values() if v == e2)))
write_tsv(RES + "/hlca_selected_donors.tsv", sd, list(sd[0].keys()))

# ---------------------------------------------------------------- cohorts
coh = []
study_idx = {(r["model"], r["family_id"]): r for r in study_rows}
UUID = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
def obj_row(cohort, model, d, role):
    corpus = sc if model == "scCello" else uce
    if d in corpus:
        r = DSI[model][d]
        return collections.OrderedDict(cohort=cohort, model=model, level="object", unit_id=d, role=role, listed=True, n_corpus=r["n_corpus"],
            denominator_release=r["denominator_release"], denominator_source=r["denominator_source"], f_release=r["f_release"],
            N_prim_release=r["N_prim_release"], f_prim=r["f_prim"], N_E2=r.get("H_N_E2", NA), f_E2=r.get("f_E2", NA), N_E3=r.get("H_N_E3", NA), f_E3=r.get("f_E3", NA),
            N_cur=r["N_cur"], f_cur=r["f_cur"], P_cur=r["P_cur"], donors_corpus=r.get("donors_corpus", NA), G_release=r["H_G_all"], g_release=r.get("g_release", NA),
            G_E2=r["H_G_E2"], g_E2=r.get("g_E2", NA), G_cur=r["G_cur"], class_release=r["class_release"], flags=r["flags"], title=r["title"])
    h = H.get(d); m = M.get(d); c = cur.get(d) or {}
    na = ((h["N_all"] if h else 0) + (0 if model == "scCello" else (m["N_all"] if m else 0))) if d in CEN else NA
    return collections.OrderedDict(cohort=cohort, model=model, level="object", unit_id=d, role=role, listed=False, n_corpus=0,
        denominator_release=na, denominator_source="census_2023-07-25" if d in CEN else "not in release", f_release=0 if na not in (NA, 0) else NA,
        N_prim_release=(h["N_prim"] if h else 0) if d in CEN else NA, N_E2=(h["N_E2"] if h else 0) if d in CEN else NA,
        N_E3=(h["N_E3"] if h else 0) if d in CEN else NA, N_cur=c.get("cell_count", NA), P_cur=c.get("primary_cell_count", NA),
        G_cur=len(c["donor_id"]) if c.get("donor_id") is not None else NA, class_release="ABSENT",
        flags=("IN_CENSUS_RELEASE" if d in CEN else "NOT_IN_CENSUS_RELEASE") + ";first_version=" + str(first_version_date(d)), title=(c.get("title") or "")[:150])
def fam_row(cohort, model, fid, status):
    r = study_idx.get((model, fid))
    base = collections.OrderedDict(cohort=cohort, model=model, level="study_family", unit_id=fid, role="family of the cohort's collection", status_workstream_A=status)
    if r is None:
        base.update(listed=False, n_corpus=0, flags="family not POSITIVE for this model in workstream A (no listed dataset)")
        return base
    base.update(listed=True, n_corpus=r["numerator_cells"], denominator_release=r["D_all"], denominator_source="census_2023-07-25 (sum over study datasets)",
                f_release=r["F_all"], N_prim_release=r["D_prim"], f_prim=r["F_prim"], N_E2=r["D_E2"], f_E2=r["F_E2"], N_E3=r["D_E3"], f_E3=r["F_E3"],
                N_cur=r["D_cur"], f_cur=r["F_cur"], donors_corpus=r["donors_corpus_pairs"], G_release=r["G_all_pairs"], g_release=r["Gf_all"],
                G_E2=r["G_E2_pairs"], g_E2=r["Gf_E2"], class_release=r["class_F_all"],
                n_datasets_release=r["n_datasets_release"], n_listed_in_release=r["n_listed_in_release"], n_absent_release=r["n_absent_release"],
                n_datasets_snapshot=r["n_datasets_snapshot"], n_absent_snapshot=r["n_absent_snapshot"], absent_reasons=r["absent_reasons"],
                flags=r["flags"], title=r["collection_names"])
    return base
seen = set()
for r in read_tsv(COHORT):
    model = r["model"]
    if model == "GeneformerV1":
        coh.append(collections.OrderedDict(cohort=r["cohort"], model=model, level="not quantifiable", status_workstream_A=r["status"],
                                           flags="Genecorpus-30M composition table has author-reported totals per source but no deposit identifier; no deposit-side denominator (PROTOCOL section 11)"))
        continue
    try:
        ev = json.loads(r["evidence"])
    except Exception:
        ev = {}
    cid = ev.get("collection_id")
    if not cid:
        coh.append(collections.OrderedDict(cohort=r["cohort"], model=model, level="not quantifiable", status_workstream_A=r["status"],
                                           flags="no CELLxGENE object (GEO series); no identifier in the inventories; no denominator"))
        continue
    fid = col2fam.get(cid, NA)
    coh.append(fam_row(r["cohort"], model, fid, r["status"]))
    ids = [x for x in (r["listed_dataset_ids_in_collection"] or "").replace(",", ";").split(";") if UUID.match(x.strip())]
    ids = [x.strip() for x in ids]
    named = [k for k in (ev.get("dataset_first_published_at_cxg_api") or {}) if UUID.match(k)]
    for d in ids:
        coh.append(obj_row(r["cohort"], model, d, "listed dataset of the cohort's collection"))
    for d in named:
        if d not in ids:
            coh.append(obj_row(r["cohort"], model, d, "object named in workstream A evidence (used object)"))
hfid = family_of(HLCA_FULL)[0]
for model in ["UCE33L", "scCello"]:
    coh.append(fam_row("HLCA (lung; workstream D)", model, hfid, "LISTED (workstream D provenance note)"))
    coh.append(obj_row("HLCA (lung; workstream D)", model, HLCA_FULL, "HLCA full object"))
    coh.append(obj_row("HLCA (lung; workstream D)", model, HLCA_CORE, "HLCA core object"))
    b = [x for x in hl if x["study"] == "Banovich_Kropski_2020"][0]
    pre = "scCello" if model == "scCello" else "UCE"
    coh.append(collections.OrderedDict(cohort="HLCA (lung; workstream D)", model=model, level="study within object", unit_id="Banovich_Kropski_2020",
        role="study of the 27 donors / 27,000 cells used in workstream D", listed="not observable (corpus has no study field)",
        n_corpus="between %d and %d (arithmetic bounds)" % (b[pre + "_lower_bound_cells"], b[pre + "_upper_bound_cells"]),
        denominator_release=b["rows_release"], denominator_source="census_2023-07-25 rows of 9f222629 whose donor_id maps to the study",
        N_prim_release=b["primary_release"], N_E2=b["E2_release"] if model == "scCello" else NA, N_E3=b["E3_release"] if model == "scCello" else NA,
        N_cur=b["cells_now"], P_cur=b["primary_now"], G_release=b["donors_release"], G_E2=b["donors_E2_release"] if model == "scCello" else NA, G_cur=b["donors_now"],
        flags=("exact-count-matched donors (exploratory): %d of %d" % (b["donors_exact_count_matched_E2"], b["donors_E2_release"])) if model == "scCello" else "no donor information in the UCE inventory"))
ccols = []
for r in coh:
    for k in r:
        if k not in ccols: ccols.append(k)
write_tsv(RES + "/cohort_coverage.tsv", coh, ccols)

# ---------------------------------------------------------------- Geneformer author-reported note
gfi = read_tsv(R + "/provenance_validation_v2/geneformer_inventory.csv", ",")
tc = sum(float(r["Total_cells"]) for r in gfi if r["Total_cells"]); tp = sum(float(r["Total_cells_passed"]) for r in gfi if r["Total_cells_passed"])
per = [float(r["Total_cells_passed"]) / float(r["Total_cells"]) for r in gfi if r["Total_cells"] and float(r["Total_cells"]) > 0 and r["Total_cells_passed"]]
write_tsv(RES + "/geneformer_author_reported.tsv", [dict(rows=len(gfi), distinct_citations=len(set(r["Source"] for r in gfi)), sum_Total_cells=int(tc), sum_Total_cells_passed=int(tp),
          pooled_passed_share=tp / tc, median_row_passed_share=quant(per, .5), q1=quant(per, .25), q3=quant(per, .75), min=min(per),
          note="AUTHOR-REPORTED pass share after the authors' own QC filters, relative to the cells the authors loaded; NOT a comparison with any deposit; no dataset identifiers")],
          ["rows", "distinct_citations", "sum_Total_cells", "sum_Total_cells_passed", "pooled_passed_share", "median_row_passed_share", "q1", "q3", "min", "note"])

# ---------------------------------------------------------------- plot-ready long table
pl = []
for model in ["scCello", "UCE33L"]:
    for r in DS[model]:
        for metric, numk, denk in [("f_release", "n_corpus", "denominator_release"), ("f_prim", "n_corpus", "N_prim_release"), ("f_E2", "n_corpus", "H_N_E2"),
                                   ("f_E3", "n_corpus", "H_N_E3"), ("f_ver", "n_corpus", "N_ver"), ("f_cur", "n_corpus", "N_cur"),
                                   ("g_release", "donors_corpus", "H_G_all"), ("g_E2", "donors_corpus", "H_G_E2")]:
            if metric in r and r[metric] != NA:
                pl.append(dict(model=model, level="dataset", unit_id=r["dataset_id"], family_id=r["family_id"], metric=metric, value=r[metric],
                               numerator=r[numk], denominator=r[denk], coverage_class=cls(r[metric]), flags=r["flags"]))
    for r in [x for x in study_rows if x["model"] == model]:
        for metric, numk, denk in [("F_all", "numerator_cells", "D_all"), ("F_prim", "numerator_cells", "D_prim"), ("F_E2", "numerator_cells", "D_E2"),
                                   ("F_E3", "numerator_cells", "D_E3"), ("F_cur", "numerator_cells", "D_cur"),
                                   ("Gf_all", "donors_corpus_pairs", "G_all_pairs"), ("Gf_E2", "donors_corpus_pairs", "G_E2_pairs")]:
            if r.get(metric, NA) != NA:
                pl.append(dict(model=model, level="study", unit_id=r["family_id"], family_id=r["family_id"], metric=metric, value=r[metric],
                               numerator=r[numk], denominator=r[denk], coverage_class=cls(r[metric]), flags=r["flags"]))
write_tsv(RES + "/plot_ready_long.tsv", pl, ["model", "level", "unit_id", "family_id", "metric", "value", "numerator", "denominator", "coverage_class", "flags"])

# ---------------------------------------------------------------- summary json
S = {"created_utc": utcnow(), "protocol_sha256": fz["sha256"],
     "scCello": {"datasets": len(sc), "rows": sum(v["n"] for v in sc.values()), "donor_categories": sum(v["donors"] for v in sc.values()),
                 "null_donor_rows": sum(v["null_donor_rows"] for v in sc.values()), "ids_in_census_release": sum(1 for d in sc if d in CEN),
                 "ids_in_current_discover": sum(1 for d in sc if d in cur)},
     "UCE33L": {"cxg_rows": len(uce), "cxg_cells": sum(v["n"] for v in uce.values()), "non_cxg_rows": len(uce_noncxg),
                "ids_in_census_release": sum(1 for d in uce if d in CEN), "ids_in_current_discover": sum(1 for d in uce if d in cur)},
     "hlca": {"donors_in_release_not_in_current_object": unmapped, "donors_mapping_to_multiple_studies": len(multi),
              "release_rows": int(gf.n_cells.sum()), "release_primary": tot_prim, "release_E2": tot_E2, "release_E3": tot_E3,
              "scCello_rows": n_sc_h, "scCello_donor_categories": sc[HLCA_FULL]["donors"], "UCE_cells": n_uce_h,
              "release_donors_E2": len(dc_E2), "exact_matched_E2": len(matched_E2)},
     "distribution_summary": dist, "presence": presence, "reconstruction_checks": rc, "fingerprint_summary": fps}
json.dump(S, open(RES + "/SUMMARY.json", "w"), indent=1, default=str)
log("ALL DONE")
