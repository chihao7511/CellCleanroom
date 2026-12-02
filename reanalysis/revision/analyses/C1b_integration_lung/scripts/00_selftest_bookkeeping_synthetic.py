"""C1b step 00 (new in C1b): writes SYNTHETIC unit files (uniform random numbers, no study data, no metric) into a sandbox so that
the bookkeeping chain 08_assemble -> 11_print_summary -> 09_receipt can be exercised before the real run starts unattended.
Run only through 00_selftest_bookkeeping_synthetic.sh, which points c1_common.C at the sandbox."""
import json, os
import numpy as np
from c1_common import C, RES, COHORTS, N_RESAMPLES, all_reps

assert C.name == "selftest_synthetic", "refusing to write synthetic units outside the sandbox"
rng = np.random.default_rng(1); cohort = "lung"; cfg = COHORTS[cohort]; reps = all_reps(cohort)
pl, pb = cfg["label_keys"][0], cfg["batch_keys"][0]


def unit(rep, lk, r):
    info = reps[rep]; mode = "full" if r == 0 else f"rs{r:02d}"
    bks = [pb] if r else (cfg["batch_keys"] if info["fit_batch_key"] is None else [info["fit_batch_key"]])
    rows = []

    def add(m, bk, l):
        rows.append(dict(metric=m, batch_key=bk, label_key=l, value=float(rng.uniform()), seconds=0.0, error=None))
    add("silhouette_label", None, lk); add("clisi_knn", None, lk)
    add("nmi_ari_cluster_labels_leiden_nmi", None, lk); add("nmi_ari_cluster_labels_leiden_ari", None, lk)
    if r == 0 and lk == pl:
        add("nmi_ari_cluster_labels_kmeans_nmi", None, lk); add("nmi_ari_cluster_labels_kmeans_ari", None, lk)
    add("graph_connectivity", None, lk)
    for bk in bks:
        add("isolated_labels", bk, lk); add("ilisi_knn", bk, None); add("kbet_per_label", bk, lk); add("silhouette_batch", bk, lk)
        add("bras", bk, lk); add("pcr_comparison", bk, None); add("pcr_batch_r2_raw", bk, None)
    u = dict(SYNTHETIC=True, cohort=cohort, rep_id=rep, base=info["base"], correction=info["correction"], fit_batch_key=info["fit_batch_key"],
             mode=mode, resample=r, label_key=lk, batch_keys=bks, n_cells=0, dims=0, n_donors=0, donors_left_out=[], n_labels_present=0,
             n_batches_present={bk: 0 for bk in bks}, knn=dict(seconds=0.0, fraction_self_first=1.0, fraction_self_in_neighbours=1.0),
             metrics=rows, seconds_total=0.0, finished_utc="SYNTHETIC")
    out = RES / "units" / cohort / mode / f"{rep}__{lk}.json"; out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(u) + "\n")


n = 0
for rep in reps:
    for lk in cfg["label_keys"]:
        unit(rep, lk, 0); n += 1
for r in range(1, N_RESAMPLES + 1):
    for rep, i in reps.items():
        if i["fit_batch_key"] in (None, pb):
            unit(rep, pl, r); n += 1
print("SYNTHETIC_UNITS_WRITTEN", n)
