"""Raw-count gate (protocol section 2) and extraction of the study's raw/X rows.

Reads raw/X sequentially in row blocks, checks every stored value of every study cell,
and writes the study rows (all cells of the study, eligible or not) to an owned CSR
cache so that later steps do not need to re-read the 5.9 GB source. No model, no fit.
"""
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import scipy.sparse as sp
from anndata._io.specs import read_elem

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c

OUT = c.owned(c.D / "results/count_evidence")
CACHE = c.owned(c.D / "data/source_cache")


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    CACHE.mkdir(parents=True, exist_ok=False)
    tick = time.monotonic()
    source_sha = c.sha(c.SOURCE_H5AD)
    assert source_sha == c.SOURCE_SHA256, "HLCA core file hash differs from workstream B record"
    with h5py.File(c.SOURCE_H5AD, "r") as f:
        obs = read_elem(f["obs"])
        assert obs.index.is_unique and not (obs.index.astype(str) == "").any()
        study = obs["study"].astype(str).eq(c.STUDY).to_numpy()
        elig = c.eligible_mask(obs)
        rows = np.flatnonzero(study)
        g = f["raw/X"]
        assert g.attrs["encoding-type"] == "csr_matrix"
        n_obs, n_var = map(int, g.attrs["shape"])
        assert n_obs == len(obs)
        ptr = g["indptr"][:]
        assert ptr[0] == 0 and ptr[-1] == g["data"].shape[0] and (np.diff(ptr) >= 0).all()
        raw_var = read_elem(f["raw/var"])
        var = read_elem(f["var"])
        assert raw_var.index.tolist() == var.index.tolist() and len(raw_var) == n_var
        stats = dict(stored_values=0, nonfinite=0, negative=0, noninteger=0, max_value=0.0)
        data_parts, index_parts, lengths = [], [], []
        step = 20000
        for a in range(0, n_obs, step):
            b = min(a + step, n_obs)
            local = rows[(rows >= a) & (rows < b)]
            if len(local) == 0:
                continue
            lo, hi = int(ptr[a]), int(ptr[b])
            data = g["data"][lo:hi]
            idx = g["indices"][lo:hi]
            block = sp.csr_matrix((data, idx, ptr[a:b + 1] - lo), shape=(b - a, n_var))
            sub = block[local - a]
            v = sub.data
            stats["stored_values"] += int(v.size)
            stats["nonfinite"] += int((~np.isfinite(v)).sum())
            stats["negative"] += int((v < 0).sum())
            stats["noninteger"] += int((v != np.floor(v)).sum())
            if v.size:
                stats["max_value"] = max(stats["max_value"], float(v.max()))
            sub.sort_indices()
            data_parts.append(sub.data.astype(g["data"].dtype, copy=False))
            index_parts.append(sub.indices.astype(np.int32))
            lengths.append(np.diff(sub.indptr))
            print("block", a, b, len(local), stats["stored_values"], round(time.monotonic() - tick), flush=True)
        indptr = np.concatenate([[0], np.cumsum(np.concatenate(lengths))]).astype(np.int64)
        x = sp.csr_matrix((np.concatenate(data_parts), np.concatenate(index_parts), indptr), shape=(len(rows), n_var))
        assert x.dtype == g["data"].dtype
        # Stored X (normalised matrix) for the first 2,000 study rows only: is it a different matrix?
        gx = f["X"]
        xptr = gx["indptr"][:]
        probe = rows[:2000]
        raw_non_integer_in_X = 0
        x_values = 0
        same_support = 0
        for r in probe:
            lo, hi = int(xptr[r]), int(xptr[r + 1])
            xv = gx["data"][lo:hi]
            x_values += xv.size
            raw_non_integer_in_X += int((xv != np.floor(xv)).sum())
            same_support += int(hi - lo == ptr[r + 1] - ptr[r])
    totals32 = np.asarray(x.sum(axis=1)).ravel()
    totals = np.asarray(x.astype(np.float64).sum(axis=1)).ravel()
    detected = np.diff(x.indptr)
    explicit_zero = int((x.data == 0).sum())
    o = obs.iloc[rows]
    obs_total = np.power(10.0, o["log10_total_counts"].to_numpy(dtype=float))
    obs_genes = o["n_genes_detected"].to_numpy(dtype=float)
    ratio = totals / obs_total
    e = elig[rows]
    sp.save_npz(CACHE / "study_raw_csr.npz", x, compressed=True)
    np.save(CACHE / "study_source_rows.npy", rows)
    (CACHE / "study_cell_ids.json").write_text(json.dumps(obs.index[rows].astype(str).tolist()))
    raw_var.to_csv(CACHE / "raw_var.csv", index_label="feature_id")
    integer_ok = stats["nonfinite"] == 0 and stats["negative"] == 0 and stats["noninteger"] == 0
    positive_ok = bool((totals[e] > 0).all())
    report = dict(
        utc=c.now(), source=str(c.SOURCE_H5AD), source_sha256=source_sha, study=c.STUDY,
        count_slot="raw/X", storage=dict(encoding="csr_matrix", data_dtype=str(x.dtype), shape=[n_obs, n_var]),
        study_cells=int(len(rows)), eligible_cells=int(e.sum()),
        every_stored_value_of_every_study_cell_checked=True, value_checks=stats,
        explicit_stored_zeros=explicit_zero,
        totals=dict(min=float(totals.min()), median=float(np.median(totals)), max=float(totals.max()),
                    zero_total_cells_all=int((totals <= 0).sum()), zero_total_cells_eligible=int((totals[e] <= 0).sum()),
                    float32_reduction_equals_float64=bool(np.array_equal(totals32.astype(np.float64), totals))),
        detected_genes=dict(min=int(detected.min()), median=float(np.median(detected)), max=int(detected.max())),
        agreement_with_obs_fields=dict(
            note="obs log10_total_counts / n_genes_detected were computed by the HLCA authors on their gene set; "
                 "the CELLxGENE object keeps 27,402 of those genes, so raw totals can be slightly lower.",
            total_ratio_raw_over_obs=dict(min=float(ratio.min()), p01=float(np.quantile(ratio, .01)), median=float(np.median(ratio)),
                                          p99=float(np.quantile(ratio, .99)), max=float(ratio.max())),
            fraction_totals_equal_within_0p5=float((np.abs(totals - obs_total) < 0.5).mean()),
            fraction_detected_genes_equal=float((detected == obs_genes).mean()),
            detected_minus_obs=dict(min=float((detected - obs_genes).min()), median=float(np.median(detected - obs_genes)),
                                    max=float((detected - obs_genes).max()))),
        stored_X_is_a_different_matrix=dict(rows_probed=int(len(probe)), stored_values=int(x_values),
            noninteger_values_in_X=int(raw_non_integer_in_X), rows_with_same_nnz_as_raw=int(same_support)),
        documentation=dict(
            source="Sikkema et al. 2023, Nat Med, PMC10287567, Methods 'HLCA core data collection' "
                   "(XML held by workstream B, sha256 e60cf69e99d193f1446625d01915be1f8c128f53a6846e92e1b3fd7d0c7c8631)",
            statements=["scRNA-seq datasets of healthy lung tissue were shared by dataset generators as raw count matrices",
                        "For ref. 6 [Deprez et al. 2020 = Barbry_Leroy_2020], the count matrices provided had ambient RNA removed",
                        "Four published studies were realigned to GRCh38/Ensembl84 (refs 5, 6, 25, 40: Travaglini, Deprez, "
                        "Goldfarbmuren, Madissoon); all other core datasets were already aligned to GRCh38 (Ensembl84) except ref. 22"],
            reading="Banovich_Kropski_2020 is not among the studies named as ambient-corrected or realigned. "
                    "obs reference_genome for this study is Homo_sapiens.GRCh38.84. The CELLxGENE object carries no uns field "
                    "describing count processing; Supplementary Table 1 of the paper (software per dataset) was not available here.",
            limits="Integer values cannot by themselves exclude an integer-preserving correction; the statement rests on the "
                   "paper's Methods. The matrix is gene-filtered by the HLCA/CELLxGENE curation (27,402 genes), so library "
                   "totals are totals over retained genes."),
        gate=dict(integer_nonnegative_finite=integer_ok, positive_totals_for_eligible=positive_ok,
                  documented_ambient_correction_for_this_study=False,
                  status="PASS_RAW_INTEGER_COUNTS" if integer_ok and positive_ok else "STOP_NOT_RAW_INTEGER_COUNTS"),
        cache=dict(path=str(CACHE), files={p.name: c.sha(p) for p in sorted(CACHE.iterdir())}),
        seconds=time.monotonic() - tick, code_sha256=c.sha(__file__), model_forwards=0, fits=0)
    c.write_new(OUT / "COUNT_EVIDENCE.json", report)
    print(json.dumps({k: report[k] for k in ("value_checks", "totals", "agreement_with_obs_fields", "stored_X_is_a_different_matrix", "gate")}, indent=1))
    if report["gate"]["status"] != "PASS_RAW_INTEGER_COUNTS":
        sys.exit(3)


if __name__ == "__main__":
    main()
