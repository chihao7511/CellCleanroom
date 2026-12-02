"""F05 - independent recomputation of the headline numbers (standard library only; no pandas; separately written).
Compares with the tables written by 04_analyze.py and writes results/INDEPENDENT_RECHECK.txt."""
import csv, json, os, sys, statistics, collections
csv.field_size_limit(10 ** 9)
R = "/path/to/cellcleanroom_work/work/as_revision_20261102"
F = R + "/revision/F_cell_level_coverage"
out = []
def P(*a):
    s = " ".join(str(x) for x in a); out.append(s); print(s, flush=True)
def tsv(p, delim="\t"):
    with open(p, newline="") as f:
        return list(csv.DictReader(f, delimiter=delim))

TENX = ["10x 5' v1", "10x 5' v2", "10x 3' v1", "10x 3' v2", "10x 3' v3", "10x 3' transcription profiling", "10x 5' transcription profiling"]
# census rows per dataset
allrows = collections.Counter(); prim = collections.Counter(); e2 = collections.Counter(); mall = collections.Counter(); mprim = collections.Counter()
donors = collections.defaultdict(set); donors_e2 = collections.defaultdict(set); per_donor_e2 = collections.defaultdict(collections.Counter)
tot = 0
for r in tsv(F + "/data/census_2023-07-25/obs_group_counts_homo_sapiens.tsv"):
    n = int(r["n_cells"]); d = r["dataset_id"]; tot += n
    allrows[d] += n; donors[d].add(r["donor_id"])
    if r["is_primary_data"] == "True":
        prim[d] += n
        if r["assay"] in TENX:
            e2[d] += n; donors_e2[d].add(r["donor_id"]); per_donor_e2[d][r["donor_id"]] += n
assert tot == 56400873
for r in tsv(F + "/data/census_2023-07-25/obs_group_counts_mus_musculus.tsv"):
    n = int(r["n_cells"]); mall[r["dataset_id"]] += n
    if r["is_primary_data"] == "True":
        mprim[r["dataset_id"]] += n
census_ids = set(r["dataset_id"] for r in tsv(F + "/data/census_2023-07-25/census_info_datasets.tsv"))
census_col = {r["dataset_id"]: r["collection_id"] for r in tsv(F + "/data/census_2023-07-25/census_info_datasets.tsv")}

sc = {r["cell_dataset_id"]: int(r["rows"]) for r in tsv(R + "/training_corpus_projection_actual_readback_v1/runtime_DATASET_PRESENCE.tsv") if r["dataset_id_is_null"] == "False"}
scd = collections.Counter(); scdl = collections.defaultdict(list)
for r in tsv(R + "/training_corpus_projection_actual_readback_v1/runtime_DATASET_LOCAL_DONOR_PRESENCE.tsv"):
    if r["dataset_id_is_null"] == "False" and r["donor_id_is_null"] == "False":
        scd[r["cell_dataset_id"]] += 1; scdl[r["cell_dataset_id"]].append(int(r["rows"]))
uce = {r["Dataset (CxG ID)"]: int(float(r["num_cells"])) for r in tsv(R + "/provenance_work/uce_inventory_v1/training_inventory.csv", ",") if r["From CZI Cell X Gene Census"] == "yes"}

def q(xs, p):
    xs = sorted(xs); k = (len(xs) - 1) * p; lo = int(k); hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)

ok = True
def cmp(name, mine, theirs, tol=1e-9):
    global ok
    good = (mine == theirs) or (isinstance(mine, float) and abs(mine - float(theirs)) <= tol)
    ok &= bool(good)
    P(("OK   " if good else "DIFF ") + name, "| recheck:", mine, "| table:", theirs)

P("Independent recheck, workstream F. Standard library only.")
dist = tsv(F + "/results/distribution_summary.tsv")
def drow(model, level, metric_prefix, subset="all"):
    return [r for r in dist if r["model"] == model and r["level"] == level and r["metric"].startswith(metric_prefix) and r["subset"] == subset][0]

# dataset level
for model, corp, fn in [("scCello", sc, "dataset_coverage_scCello.tsv"), ("UCE33L", uce, "dataset_coverage_UCE.tsv")]:
    tab = {r["dataset_id"]: r for r in tsv(F + "/results/" + fn)}
    fr = []; fp = []; nd = 0
    for d, n in corp.items():
        if d in census_ids:
            den = allrows[d] + (mall[d] if model == "UCE33L" else 0)
            pr = prim[d] + (mprim[d] if model == "UCE33L" else 0)
            if den > 0:
                f = n / den; fr.append(f)
                if abs(f - float(tab[d]["f_release"])) > 1e-12:
                    nd += 1
            if pr > 0:
                fp.append(n / pr)
    P("[%s] datasets with census denominator: %d; per-dataset f_release mismatches vs table: %d" % (model, len(fr), nd)); ok &= (nd == 0)
    dr = drow(model, "dataset", "f_release", "census-denominator rows only")
    cmp("[%s] dataset f_release median (census rows)" % model, q(fr, .5), dr["median"])
    cmp("[%s] dataset f_release q1" % model, q(fr, .25), dr["q1"]); cmp("[%s] dataset f_release q3" % model, q(fr, .75), dr["q3"])
    cmp("[%s] datasets >=0.95" % model, sum(1 for x in fr if x >= .95), int(dr["n_FULL"]) + int(dr["n_OVER_100"]))
    cmp("[%s] datasets <0.50" % model, sum(1 for x in fr if x < .5), int(dr["n_PARTIAL_BELOW_50"]) + int(dr["n_MINIMAL"]))
    cmp("[%s] datasets <0.05" % model, sum(1 for x in fr if x < .05), int(dr["n_MINIMAL"]))
    dr = drow(model, "dataset", "f_prim")
    cmp("[%s] dataset f_prim median" % model, q(fp, .5), dr["median"])
    cmp("[%s] datasets f_prim > 1" % model, sum(1 for x in fp if x > 1), int(dr["n_OVER_100"]))
# scCello E2 and donors
tab = {r["dataset_id"]: r for r in tsv(F + "/results/dataset_coverage_scCello.tsv")}
fe = [sc[d] / e2[d] for d in sc if e2[d] > 0]
cmp("[scCello] dataset f_E2 median", q(fe, .5), drow("scCello", "dataset", "f_E2")["median"])
cmp("[scCello] datasets with n == N_E2", sum(1 for d in sc if e2[d] == sc[d]), sum(1 for r in tab.values() if r["exact_E2"] == "True"))
cmp("[scCello] datasets with n > N_E2", sum(1 for d in sc if d in census_ids and sc[d] > e2[d]), sum(1 for r in tab.values() if "EXCEEDS_DOCUMENTED_ELIGIBLE" in r["flags"]))
gr = [scd[d] / len(donors[d]) for d in sc if donors[d]]
cmp("[scCello] dataset g_release median", q(gr, .5), drow("scCello", "dataset", "g_release")["median"])
ge = [scd[d] / len(donors_e2[d]) for d in sc if donors_e2[d]]
cmp("[scCello] dataset g_E2 median", q(ge, .5), drow("scCello", "dataset", "g_E2")["median"])
cmp("[scCello] sum N_E2 over corpus datasets", sum(e2[d] for d in sc), int([r for r in tsv(F + "/results/reconstruction_checks.tsv") if r["check"] == "sum N_E2 over corpus datasets"][0]["reconstructed_or_observed"]))
cmp("[scCello] release datasets with N_E2>0", sum(1 for d in e2 if e2[d] > 0), int(tsv(F + "/results/reconstruction_checks.tsv")[0]["reconstructed_or_observed"]))

# study level
snap = json.load(open(R + "/revision/A_provenance_validation/data/inputs/cellxgene_collections.json"))
ds_col = {}
for c in snap:
    for d in c["datasets"]:
        ds_col[d["dataset_id"]] = c["collection_id"]
truth = tsv(R + "/revision/A_provenance_validation/results/truth_table.tsv")
st = tsv(F + "/results/study_coverage.tsv")
for model, corp, lab in [("scCello", sc, "scCello_label"), ("UCE33L", uce, "UCE33L_label")]:
    Fa = []; Fp = []; nabs = 0; nstud = 0; mism = 0
    stab = {r["family_id"]: r for r in st if r["model"] == model}
    for t in truth:
        if t[lab] != "POSITIVE":
            continue
        cols = set(x.strip() for x in t["collection_ids"].split(";"))
        members = set(d for d, c in ds_col.items() if c in cols and d in census_ids) | set(d for d, c in census_col.items() if c in cols)
        listed = [d for d in corp if ds_col.get(d) in cols or (d not in ds_col and census_col.get(d) in cols)]
        num = sum(corp[d] for d in listed)
        den = sum(allrows[d] + (mall[d] if model == "UCE33L" else 0) for d in members)
        dp = sum(prim[d] + (mprim[d] if model == "UCE33L" else 0) for d in members)
        nstud += 1
        if any(d not in census_ids for d in listed):
            continue  # fallback-denominator families are compared in the main table only
        if den:
            Fa.append(num / den)
            if abs(num / den - float(stab[t["family_id"]]["F_all"])) > 1e-12: mism += 1
        if dp:
            Fp.append(num / dp)
        nabs += len(members - set(listed))
    P("[%s] families: %d; with census-only denominators: %d; per-family F_all mismatches vs table: %d" % (model, nstud, len(Fa), mism)); ok &= (mism == 0)
    sub = [r for r in st if r["model"] == model and "FALLBACK_DENOMINATOR" not in r["flags"]]
    cmp("[%s] study F_all median (families without fallback)" % model, q(Fa, .5), q([float(r["F_all"]) for r in sub], .5))
    cmp("[%s] study F_prim median (families without fallback)" % model, q(Fp, .5), q([float(r["F_prim"]) for r in sub if r["F_prim"] != ""], .5))
    cmp("[%s] studies F_all >= 0.95" % model, sum(1 for x in Fa if x >= .95), sum(1 for r in sub if float(r["F_all"]) >= .95))
    cmp("[%s] studies F_all < 0.50" % model, sum(1 for x in Fa if x < .5), sum(1 for r in sub if float(r["F_all"]) < .5))
    cmp("[%s] absent release datasets in listed studies" % model, nabs, sum(int(r["n_absent_release"]) for r in sub))

# HLCA
H = "9f222629-9e39-47d0-b83f-e08d610c7479"
tab_u = {r["dataset_id"]: r for r in tsv(F + "/results/dataset_coverage_UCE.tsv")}
P("[HLCA] release rows", allrows[H], "primary", prim[H], "E2", e2[H], "donors", len(donors[H]), "donors E2", len(donors_e2[H]),
  "| scCello rows", sc[H], "donor categories", scd[H], "| UCE cells", uce[H])
cmp("[HLCA] scCello f_release", sc[H] / allrows[H], tab[H]["f_release"]); cmp("[HLCA] scCello f_E2", sc[H] / e2[H], tab[H]["f_E2"])
cmp("[HLCA] UCE f_release", uce[H] / (allrows[H] + mall[H]), tab_u[H]["f_release"]); cmp("[HLCA] UCE f_prim", uce[H] / prim[H], tab_u[H]["f_prim"])
cc = collections.Counter(scdl[H]); cr = collections.Counter(per_donor_e2[H].values())
m = sum(1 for dn, v in per_donor_e2[H].items() if cr[v] == 1 and cc.get(v, 0) == 1)
fp = {r["dataset_id"]: r for r in tsv(F + "/results/donor_count_fingerprint_by_dataset.tsv")}
cmp("[HLCA] exact-count-matched donors (E2)", m, int(fp[H]["exact_count_matched_E2"]))
P("RESULT:", "ALL CHECKS AGREE" if ok else "DISAGREEMENTS FOUND")
open(F + "/results/INDEPENDENT_RECHECK.txt", "w").write("\n".join(out) + "\n")
sys.exit(0 if ok else 1)
