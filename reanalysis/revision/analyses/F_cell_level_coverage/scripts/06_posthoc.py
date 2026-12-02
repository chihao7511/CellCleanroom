"""F06 - post hoc explanatory tables (AMENDMENTS.md, notes P1-P5). Not part of the frozen protocol; every output
file name starts with posthoc_. Standard library + pandas/pyarrow. Metadata only."""
import os, sys, json, re, csv, collections
os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import pyarrow.parquet as pq
csv.field_size_limit(10 ** 9)
RES = F + "/results"
g = read_tsv(F + "/data/census_2023-07-25/obs_group_counts_homo_sapiens.tsv")
cds = {r["dataset_id"]: r for r in read_tsv(F + "/data/census_2023-07-25/census_info_datasets.tsv")}
cur = {d["dataset_id"]: d for d in json.load(open(F + "/data/raw/discover/datasets_all.json"))}
sc = {r["cell_dataset_id"]: int(r["rows"]) for r in read_tsv(SCCELLO_DS) if r["dataset_id_is_null"] == "False"}
uce = {r["Dataset (CxG ID)"]: int(float(r["num_cells"])) for r in read_tsv(UCE_INV, ",") if r["From CZI Cell X Gene Census"] == "yes"}
TENX = {"10x 5' v1", "10x 5' v2", "10x 3' v1", "10x 3' v2", "10x 3' v3", "10x 3' transcription profiling", "10x 5' transcription profiling"}
HLCA_FULL = "9f222629-9e39-47d0-b83f-e08d610c7479"

# ---- P1: where else in the release do the Banovich_Kropski_2020 donors occur, and are any of their rows primary?
obs = pq.read_table(HLCA_OBS, columns=["donor_id", "study"]).to_pandas()
obs["donor_id"] = obs.donor_id.astype(str); obs["study"] = obs.study.astype(str)
ban = sorted(set(obs.donor_id[obs.study == "Banovich_Kropski_2020"]))
tok = {d: d.split("483747")[-1] for d in ban}
assert len(set(tok.values())) == len(ban) and all(len(x) >= 5 for x in tok.values()), tok
la = read_tsv(LUNG_ASSIGN, ",")
sel = set(r["donor_id"].replace("sikkemalisa_001_", "sikkemalisa_002_") for r in la)
assert sel <= set(ban) and len(sel) == 27
tokset = set(tok.values()); seltok = set(tok[d] for d in sel)
agg = collections.defaultdict(lambda: collections.Counter()); don = collections.defaultdict(set); dons = collections.defaultdict(set)
for r in g:
    did = r["donor_id"]
    hit = [x for x in tokset if did == x or did.endswith(x)]
    if not hit:
        continue
    assert len(hit) == 1 or len(set(hit)) >= 1
    h = max(hit, key=len)
    n = int(r["n_cells"]); d = r["dataset_id"]
    agg[d]["rows"] += n
    if r["is_primary_data"] == "True":
        agg[d]["primary_rows"] += n
        if r["assay"] in TENX:
            agg[d]["rows_passing_released_code_filter"] += n
    don[d].add(h)
    if h in seltok:
        agg[d]["rows_of_27_selected_donors"] += n
        if r["is_primary_data"] == "True":
            agg[d]["primary_rows_of_27_selected_donors"] += n
        dons[d].add(h)
rows = []
for d in sorted(agg):
    rows.append(dict(dataset_id=d, dataset_title=cds[d]["dataset_title"][:100], collection_name=cds[d]["collection_name"][:100], collection_doi=cds[d]["collection_doi"],
                     banovich_donor_tokens_found=len(don[d]), rows=agg[d]["rows"], primary_rows=agg[d]["primary_rows"],
                     rows_passing_released_code_filter=agg[d]["rows_passing_released_code_filter"],
                     selected_27_donors_found=len(dons[d]), rows_of_27_selected_donors=agg[d]["rows_of_27_selected_donors"],
                     primary_rows_of_27_selected_donors=agg[d]["primary_rows_of_27_selected_donors"],
                     in_scCello_corpus=d in sc, scCello_rows_of_dataset=sc.get(d, 0), in_UCE_inventory=d in uce, UCE_cells_of_dataset=uce.get(d, 0)))
write_tsv(RES + "/posthoc_banovich_donors_across_release.tsv", rows, list(rows[0].keys()))
P1 = dict(banovich_donors_in_current_full_object=len(ban), datasets_in_release_carrying_these_donor_tokens=len(rows),
          total_rows=sum(r["rows"] for r in rows), total_primary_rows=sum(r["primary_rows"] for r in rows),
          total_primary_rows_of_27_selected=sum(r["primary_rows_of_27_selected_donors"] for r in rows),
          method="donor_id equal to or ending with the donor token (text after '483747' in the HLCA donor_id, e.g. THD0001, VUHD66); a deposit of the same people under unrelated donor labels would not be found")

# ---- P2: listed identifiers that are not in the hosted Census 2023-07-25 release
nj = [r for r in read_tsv(RES + "/nonjoining_and_over100.tsv") if "ID_NOT_IN_CENSUS_RELEASE" in r["issue"]]
rows2 = []
for r in nj:
    c = cur.get(r["dataset_id"]) or {}
    rows2.append(dict(model=r["model"], dataset_id=r["dataset_id"], n_corpus=r["n_corpus"], N_version_at_cutoff=r["N_ver"], first_version_date=r["first_version_date"],
                      current_tissue_type=";".join(sorted(set(str(t.get("tissue_type")) for t in c.get("tissue", [])))),
                      current_tissue=";".join(sorted(t["label"] for t in c.get("tissue", [])))[:80],
                      current_assay=";".join(sorted(a["label"] for a in c.get("assay", []))), current_organism=";".join(sorted(o["label"] for o in c.get("organism", []))),
                      collection_name=(c.get("collection_name") or "")[:100], collection_doi=c.get("collection_doi") or "", title=(c.get("title") or "")[:80]))
write_tsv(RES + "/posthoc_listed_ids_not_in_census_release.tsv", rows2, list(rows2[0].keys()))
P2 = {m: dict(collections.Counter(r["current_tissue_type"] for r in rows2 if r["model"] == m)) for m in ["scCello", "UCE33L"]}
P2["collections"] = {m: dict(collections.Counter(r["collection_name"][:60] for r in rows2 if r["model"] == m)) for m in ["scCello", "UCE33L"]}

# ---- P3: the cancer keyword rule does not reproduce the authors' exclusion
ds = read_tsv(RES + "/dataset_coverage_scCello.tsv")
over = [r for r in ds if r["f_E3"] and float(r["f_E3"]) > 1]
rows3 = [dict(dataset_id=r["dataset_id"], n_corpus=r["n_corpus"], N_E2=r["H_N_E2"], N_E3_keyword_rule=r["H_N_E3"], rows_with_cancer_label_passing_E2=r["H_N_E2_cancer"],
              minimum_cancer_labelled_rows_in_corpus=int(r["n_corpus"]) - int(r["H_N_E3"]), cancer_rule_labels=r["cancer_rule_labels"], title=r["title"]) for r in over]
write_tsv(RES + "/posthoc_cancer_rule_exceedances.tsv", rows3, list(rows3[0].keys()))
P3 = dict(datasets_where_corpus_exceeds_keyword_rule=len(over), minimum_cancer_labelled_rows_in_corpus=sum(x["minimum_cancer_labelled_rows_in_corpus"] for x in rows3),
          rows_removed_by_keyword_rule_over_corpus_datasets=sum(int(r["H_N_E2_cancer"]) for r in ds if r["H_N_E2_cancer"]))

# ---- P4: largest gap component per study
st = read_tsv(RES + "/study_coverage.tsv")
rows4 = []
for model in ["scCello", "UCE33L"]:
    for cl in ["FULL", "HIGH_PARTIAL", "PARTIAL_BELOW_50", "MINIMAL"]:
        cc = collections.Counter()
        for r in st:
            if r["model"] != model or r["class_F_all"] != cl:
                continue
            num = int(r["numerator_cells"]); Da = int(r["D_all"]); Dp = int(r["D_prim"])
            comp = {"non_primary_rows": Da - Dp}
            if model == "scCello":
                De = int(r["D_E2"]); comp["non_10x_primary_rows"] = Dp - De; comp["residual_after_released_code_filter"] = De - num
            else:
                comp["residual_after_primary_filter"] = Dp - num
            k = "none (numerator equals deposited rows)" if Da == num else max(comp, key=lambda x: comp[x])
            if "FALLBACK_DENOMINATOR" in r["flags"]:
                k += " [family has a listed dataset outside the Census release]"
            cc[k] += 1
        for k, v in sorted(cc.items()):
            rows4.append(dict(model=model, class_F_all=cl, largest_gap_component=k, n_studies=v))
write_tsv(RES + "/posthoc_study_largest_gap_component.tsv", rows4, ["model", "class_F_all", "largest_gap_component", "n_studies"])

# ---- P5: primary-flag changes since the release, per listed dataset (sign and size)
rows5 = []
for model, fn in [("scCello", "dataset_coverage_scCello.tsv"), ("UCE33L", "dataset_coverage_UCE.tsv")]:
    for r in read_tsv(RES + "/" + fn):
        if "PRIMARY_FLAG_CHANGED" in r["flags"]:
            rows5.append(dict(model=model, dataset_id=r["dataset_id"], N_prim_release=r["N_prim_release"], P_cur=r["P_cur"], change=int(r["P_cur"]) - int(r["N_prim_release"]),
                              N_all_release=r["N_all_release"], N_cur=r["N_cur"], n_corpus=r["n_corpus"], title=r["title"]))
write_tsv(RES + "/posthoc_primary_flag_changes.tsv", rows5, list(rows5[0].keys()))
u = {}
for r in rows5:
    u[r["dataset_id"]] = r
P5 = dict(distinct_datasets=len(u), became_more_primary=sum(1 for r in u.values() if r["change"] > 0), became_less_primary=sum(1 for r in u.values() if r["change"] < 0),
          cells_gained_primary=sum(r["change"] for r in u.values() if r["change"] > 0), cells_lost_primary=-sum(r["change"] for r in u.values() if r["change"] < 0))
json.dump(dict(created_utc=utcnow(), P1_banovich=P1, P2_not_in_release=P2, P3_cancer_rule=P3, P5_primary_flag_changes=P5), open(RES + "/posthoc_SUMMARY.json", "w"), indent=1)
print(json.dumps(dict(P1=P1, P2=P2, P3=P3, P5=P5), indent=1))
for r in rows: print(r)
for r in rows4: print(r)
