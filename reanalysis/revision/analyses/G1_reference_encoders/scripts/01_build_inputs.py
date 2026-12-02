"""G1 step 1 - materialise the inputs. Metadata and raw counts only: no fit, no forward pass, no prediction.

  data/reference/  the distinct cells of the ten primary L8 panels of B2 (5 studies x native / matched), raw counts read
                   directly from raw/X of the HLCA full object (the object B2 used) and placed on the 27,402-gene axis of
                   the workstream-D query file; encoder receipt in the cellcleanroom.external_counts.v1 schema
  data/panels/     panel membership (row index into the reference file)
  data/query/      the workstream-D lung cohort cells that carry one of the 8 labels (rows of D's lung_counts.h5ad),
                   plus the same cells' counts from the full object on the same axis (secondary S1)
  data/expression/ the gene universe of the expression arms (D axis intersected with B2's shared axis)
  data/gate/       equivalence-gate input: first 64 cells of D's lung cohort, same order
Usage: <venv-geneformer python> -B scripts/01_build_inputs.py"""
import json
import os
import sys
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
import anndata as ad
import h5py
import numpy as np
import pandas as pd
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parent))
import g1_common as g

DATA = g.owned(g.G1 / "data")


def direct_rows(rows):
    """Rows of raw/X of the full object, read with anndata's backed reader, returned in the given order."""
    rows = np.asarray(rows, dtype=np.int64)
    order = np.argsort(rows, kind="stable")
    source = ad.read_h5ad(g.FULL_H5AD, backed="r")
    try:
        ids = source.obs_names[rows].astype(str).tolist()
        var = source.raw.var_names.astype(str).tolist()
        x = source.raw.X[rows[order], :]
        x = sparse.csr_matrix(x)[np.argsort(order, kind="stable"), :].tocsr()
    finally:
        source.file.close()
    return ids, var, x


def from_b2_cache(study, cell_ids, full_ids):
    rows = np.load(g.B2 / "data/counts_cache" / (study + ".rows.npy"))
    x = sparse.load_npz(g.B2 / "data/counts_cache" / (study + ".counts.npz")).tocsr()
    where = pd.Series(np.arange(len(rows)), index=full_ids[rows])
    return x[where.loc[list(cell_ids)].to_numpy()]


def to_axis(x, full_var, axis):
    """Columns of the full-object matrix placed on the target axis; genes absent from the full object are zero."""
    pos = pd.Series(np.arange(len(full_var)), index=full_var)
    present = np.array([v in pos.index for v in axis])
    src = pos.loc[np.asarray(axis)[present]].to_numpy()
    m = sparse.csr_matrix((np.ones(len(src), dtype=np.float32), (src, np.flatnonzero(present))), shape=(len(full_var), len(axis)))
    y = (x.astype(np.float32) @ m).tocsr()
    y.sum_duplicates(); y.eliminate_zeros(); y.sort_indices()
    y.indices = y.indices.astype(np.int32); y.indptr = y.indptr.astype(np.int32)
    return y, present


def check_counts(x, what):
    g.need(x.dtype == np.float32 and np.isfinite(x.data).all() and (x.data > 0).all() and (x.data == np.floor(x.data)).all(), "Not raw counts: " + what)
    t64 = np.asarray(x.astype(np.float64).sum(axis=1)).ravel()
    g.need((t64 > 0).all() and np.array_equal(np.asarray(x.sum(axis=1)).ravel().astype(np.float64), t64), "Totals: " + what)
    return t64


def main():
    for sub in ("reference", "panels", "query", "expression", "gate"):
        (DATA / sub).mkdir(exist_ok=False)
    info = dict(utc_start=g.now(), fits=0, model_forwards=0, predictions=0)
    g.need(g.sha(g.FULL_H5AD) == g.FULL_SHA256, "HLCA full object changed")
    panels = g.read(g.B2 / "results/panels/PANELS.json")
    pinfo = {(p["label_set"], p["composition"], p["reference"]): p for p in panels["panels"]}

    # ---- panels and their union -------------------------------------------------------------------------------
    man = {}
    for comp in g.COMPOSITIONS:
        for s in g.REFERENCES:
            p = pinfo[("L8", comp, s)]
            path = g.B2 / "results/panels" / p["manifest"]
            g.need(g.sha(path) == p["sha256"], "B2 manifest changed: " + p["manifest"])
            m = pd.read_csv(path, dtype=str)
            g.need(len(m) == 1800 and m.cell_id.is_unique and set(m.study) == {s} and set(m.label) == set(g.L8), "Panel content: " + p["manifest"])
            g.need(m.label.value_counts().to_dict() == p["label_counts"], "Panel label counts: " + p["manifest"])
            man[(comp, s)] = m
    allrows = pd.concat([m.assign(composition=c) for (c, s), m in man.items()], ignore_index=True)
    g.need(allrows.groupby("cell_id")[["row", "study", "donor", "sample", "assay", "label", "label_origin"]].nunique().eq(1).all().all(), "Conflicting panel rows")
    union = allrows.drop_duplicates("cell_id").drop(columns="composition")
    union["study_rank"] = union.study.map({s: i for i, s in enumerate(g.REFERENCES)})
    union = union.sort_values(["study_rank", "cell_id"], kind="mergesort").drop(columns="study_rank").reset_index(drop=True)
    for comp in g.COMPOSITIONS:
        member = set(allrows.cell_id[allrows.composition == comp])
        union["in_" + comp] = union.cell_id.isin(member).astype(int)
    ids = union.cell_id.tolist()
    g.need(len(set(ids)) == len(ids), "Duplicate reference cell IDs")

    # ---- reference counts: direct read from the source, cross-checked against B2's cache ---------------------------
    src_ids, full_var, x_full = direct_rows(union.row.astype(np.int64).to_numpy())
    g.need(src_ids == ids, "Source obs names differ from the B2 manifests")
    g.need(x_full.dtype == np.float32 and len(set(full_var)) == len(full_var) == 55329, "Unexpected source matrix")
    full_ids = pd.read_parquet(g.SCREEN / "data/obs/lung_hlca_full.obs.prepared.parquet", columns=["study"]).index.astype(str)
    cache_equal = {}
    for s in g.REFERENCES:
        k = np.flatnonzero((union.study == s).to_numpy())
        cached = from_b2_cache(s, union.cell_id[k], full_ids)
        cache_equal[s] = bool((cached.astype(np.float32) != x_full[k]).nnz == 0 and cached.nnz == x_full[k].nnz)
        g.need(cache_equal[s], "Direct source read differs from B2's cached counts: " + s)
    dq = ad.read_h5ad(g.D / "data/lung/lung_counts.h5ad")
    d_receipt = g.read(g.D / "data/lung/lung_receipt.json")
    g.need(g.sha(g.D / "data/lung/lung_counts.h5ad") == d_receipt["input_sha256"], "D query counts changed")
    axis = dq.var_names.tolist()
    g.need(g.ordered_digest(axis) == d_receipt["ordered_gene_ids_sha256"] and len(axis) == 27402, "D gene axis")
    x_ref, present = to_axis(x_full, full_var, axis)
    totals = check_counts(x_ref, "reference")
    total_full = np.asarray(x_full.astype(np.float64).sum(axis=1)).ravel()
    var = dq.var.copy()
    var["present_in_full_object_axis"] = present.astype(int)
    obs = union.set_index("cell_id").rename(columns={"row": "source_row"})
    obs.index.name = None
    obs["n_counts"] = totals
    ref = ad.AnnData(X=x_ref, obs=obs, var=var)
    ref.uns["lineage"] = dict(source_sha256=g.FULL_SHA256, count_slot="raw/X", gene_axis="workstream D lung_counts.h5ad var (27,402 Ensembl IDs)",
                              panels_sha256=g.sha(g.B2 / "results/panels/PANELS.json"))
    out = DATA / "reference"
    path = out / "reference_counts.h5ad"
    ref.write_h5ad(path, compression="gzip")
    (out / "cell_ids.json").write_text(json.dumps(ids, indent=0) + "\n")
    (out / "cell_ids.txt").write_text("\n".join(ids) + "\n")
    union.to_csv(out / "reference_cells.csv", index=False)
    back = ad.read_h5ad(path)
    g.need(back.obs_names.tolist() == ids and back.var_names.tolist() == axis and back.X.dtype == np.float32
           and (back.X != x_ref).nnz == 0 and np.array_equal(back.obs.n_counts.to_numpy(), totals), "Reference file readback")
    receipt = dict(schema="cellcleanroom.external_counts.v1", status="FROZEN", input_h5ad=str(path), input_sha256=g.sha(path), count_slot="X",
        n_cells=len(ids), n_genes=len(axis), cell_ids_json=str(out / "cell_ids.json"), cell_ids_sha256=g.sha(out / "cell_ids.json"),
        ordered_cell_ids_sha256=g.ordered_digest(ids), ordered_gene_ids_sha256=g.ordered_digest(axis), gene_symbol_column=d_receipt["gene_symbol_column"],
        selection_manifest_path=str(out / "reference_cells.csv"), selection_manifest_sha256=g.sha(out / "reference_cells.csv"),
        source_provenance=dict(source_sha256=g.FULL_SHA256, source_count_slot="raw/X",
            evidence="HLCA full object raw/X; integer/non-negative/finite for every eligible cell of these studies: " + str(g.B2 / "results/COUNT_EVIDENCE.json")
                     + "; direct backed read of the selected rows, identical to B2's cache"),
        scope="Workstream G1: distinct cells of the ten primary L8 reference panels of B2; raw counts in source dtype on the workstream-D gene axis")
    g.write_new(out / "reference_receipt.json", receipt)
    sys.path.insert(0, str(g.REV.parents[1]))
    sys.path.insert(0, str(g.REV / "external_inference_v1"))
    from run_inference import validate_input
    for model in g.MODELS:
        validate_input(path, out / "reference_receipt.json", g.sha(out / "reference_receipt.json"), model)

    # ---- panel membership -------------------------------------------------------------------------------------------
    where = pd.Series(np.arange(len(ids)), index=ids)
    rows = []
    for (comp, s), m in man.items():
        rows.append(pd.DataFrame(dict(composition=comp, reference=s, cell_id=m.cell_id, reference_row=where.loc[m.cell_id].to_numpy(),
                                      donor=m.donor, assay=m.assay, label=m.label, label_origin=m.label_origin)))
    pd.concat(rows, ignore_index=True).to_csv(DATA / "panels/panels_long.csv", index=False)

    # ---- query --------------------------------------------------------------------------------------------------
    a = pd.read_csv(g.D / "data/lung/assignments.csv", keep_default_na=False, dtype=str)
    g.need(g.sha(g.D / "data/lung/assignments.csv") == d_receipt["selection_manifest_sha256"] and a.cell_id.tolist() == dq.obs_names.tolist(), "D assignments")
    qi = panels["composition"]["L8"]["query"]
    g.need(g.sha(g.B2 / "results/panels" / qi["manifest"]) == qi["sha256"], "B2 query manifest changed")
    qman = pd.read_csv(g.B2 / "results/panels" / qi["manifest"], dtype=str)
    q = a.merge(qman[["cell_id", "row", "donor", "label"]].rename(columns={"row": "full_object_row", "donor": "donor_b2"}), on="cell_id", how="inner")
    q = q.sort_values("master_row", key=lambda v: v.astype(int), kind="mergesort").reset_index(drop=True)
    g.need((q.label == q.ann_level_3).all() and set(q.label) == set(g.L8), "Query labels differ between B2 and D")
    g.need(int(a.ann_level_3.isin(g.L8).sum()) == len(q), "D cells with an L8 label missing from the B2 query manifest")
    g.need(q.groupby("donor_id").donor_b2.nunique().eq(1).all() and q.groupby("donor_b2").donor_id.nunique().eq(1).all(), "Donor mapping not one to one")
    query = q[["cell_id", "master_row", "full_object_row", "donor_id", "donor_b2", "sample", "assay", "label"]]
    query.to_csv(DATA / "query/query_cells.csv", index=False)
    qrows = query.master_row.astype(int).to_numpy()
    xq_core = dq.X.tocsr()[qrows]
    check_counts(xq_core, "query (core object)")
    q_src_ids, full_var2, xq_full_src = direct_rows(query.full_object_row.astype(np.int64).to_numpy())
    g.need(q_src_ids == query.cell_id.tolist() and full_var2 == full_var, "Query rows in the full object")
    cached = from_b2_cache(g.QUERY_STUDY, query.cell_id, full_ids)
    g.need((cached.astype(np.float32) != xq_full_src).nnz == 0 and cached.nnz == xq_full_src.nnz, "Direct query read differs from B2's cache")
    xq_full, _ = to_axis(xq_full_src, full_var, axis)
    check_counts(xq_full, "query (full object)")
    sparse.save_npz(DATA / "query/query_counts_fullobject_daxis.npz", xq_full, compressed=True)

    # ---- gene universe of the expression arms -------------------------------------------------------------------------
    shared = open(g.B2 / "data/selected/genes.txt").read().split()
    import hashlib
    b2_axis_digest = hashlib.sha256(("ordered-json-ids-v1:" + json.dumps(shared, separators=(",", ":"))).encode()).hexdigest()
    g.need(b2_axis_digest == g.read(g.B2 / "results/INPUTS.json")["gene_axis"]["gene_ids_sha256"] and len(shared) == 15777, "B2 shared axis")
    in_shared = np.isin(np.asarray(axis), shared)
    cols = np.flatnonzero(in_shared)
    g.need(present[cols].all(), "A shared gene is absent from the full-object axis")
    pd.DataFrame(dict(gene_id=np.asarray(axis)[cols], d_axis_column=cols, gene_symbol=var[d_receipt["gene_symbol_column"]].to_numpy()[cols])).to_csv(
        DATA / "expression/expression_gene_universe.csv", index=False)
    tot_ref_u = np.asarray(x_ref[:, cols].astype(np.float64).sum(axis=1)).ravel()
    tot_q_u = np.asarray(xq_core[:, cols].astype(np.float64).sum(axis=1)).ravel()
    tot_qf_u = np.asarray(xq_full[:, cols].astype(np.float64).sum(axis=1)).ravel()
    g.need((tot_ref_u > 0).all() and (tot_q_u > 0).all() and (tot_qf_u > 0).all(), "Zero-total cell on the expression gene universe")

    # ---- dictionary support of the reference cells (same masks as D's coverage audit; no model loaded) ---------------
    support = pd.read_csv(g.D / "results/coverage/feature_support.tsv.gz", sep="\t")
    g.need(support.source_feature_id.tolist() == axis, "D feature-support axis")
    dictionary = {}
    for col in ("geneformer_v1_supported", "scgpt_cp_supported", "uce_supported"):
        mask = support[col].to_numpy(dtype=bool)
        mass = np.asarray(x_ref[:, np.flatnonzero(mask)].astype(np.float64).sum(axis=1)).ravel()
        detected = np.diff(x_ref[:, np.flatnonzero(mask)].tocsr().indptr)
        dictionary[col] = dict(zero_support_cells=int((mass == 0).sum()), min_supported_counts=float(mass.min()), min_supported_detected_genes=int(detected.min()),
                               count_mass_fraction_median=float(np.median(mass / totals)), count_mass_fraction_min=float((mass / totals).min()),
                               by_study={s: float(np.median((mass / totals)[(union.study == s).to_numpy()])) for s in g.REFERENCES})
        g.need(dictionary[col]["zero_support_cells"] == 0, "A reference cell has no gene in a model dictionary: " + col)

    # ---- gate input: exact prefix of D's lung cohort --------------------------------------------------------------
    n = 64
    gate = dq[:n].copy()
    gid = gate.obs_names.tolist()
    g.need(gid == a.cell_id.tolist()[:n], "Gate prefix")
    gp = DATA / "gate/lung64_counts.h5ad"
    gate.write_h5ad(gp, compression="gzip")
    (DATA / "gate/lung64_cell_ids.json").write_text(json.dumps(gid, indent=0) + "\n")
    gb = ad.read_h5ad(gp)
    g.need(gb.obs_names.tolist() == gid and gb.var_names.tolist() == axis and gb.X.dtype == dq.X.dtype and (gb.X != dq.X[:n]).nnz == 0
           and np.array_equal(gb.obs.n_counts.to_numpy(), dq.obs.n_counts.to_numpy()[:n]), "Gate file readback")
    g.write_new(DATA / "gate/lung64_receipt.json", dict(schema="cellcleanroom.external_counts.v1", status="FROZEN", input_h5ad=str(gp), input_sha256=g.sha(gp),
        count_slot="X", n_cells=n, n_genes=len(axis), cell_ids_json=str(DATA / "gate/lung64_cell_ids.json"), cell_ids_sha256=g.sha(DATA / "gate/lung64_cell_ids.json"),
        ordered_cell_ids_sha256=g.ordered_digest(gid), ordered_gene_ids_sha256=g.ordered_digest(axis), gene_symbol_column=d_receipt["gene_symbol_column"],
        source_provenance=d_receipt["source_provenance"], parent_input_sha256=d_receipt["input_sha256"], parent_input_path=d_receipt["input_h5ad"],
        scope="Exact first 64 rows of the workstream-D lung cohort counts; technical equivalence gate for the G1 copy of the encoder wrapper only"))

    # ---- record --------------------------------------------------------------------------------------------------
    def stats(v):
        return dict(min=float(np.min(v)), median=float(np.median(v)), max=float(np.max(v)))
    per_study = {}
    for s in g.REFERENCES:
        k = (union.study == s).to_numpy()
        per_study[s] = dict(distinct_cells=int(k.sum()), native_only=int((k & (union.in_native == 1) & (union.in_matched == 0)).sum()),
            matched_only=int((k & (union.in_native == 0) & (union.in_matched == 1)).sum()), in_both=int((k & (union.in_native == 1) & (union.in_matched == 1)).sum()),
            donors=int(union.donor[k].nunique()), assays=union.assay[k].value_counts().to_dict(), label_origin=g.LABEL_ORIGIN[s],
            total_counts_on_d_axis=stats(totals[k]), count_mass_dropped_outside_d_axis=float(1 - totals[k].sum() / total_full[k].sum()),
            total_counts_on_expression_universe=stats(tot_ref_u[k]), direct_read_equals_b2_cache=cache_equal[s],
            label_counts={c: man[(c, s)].label.value_counts().reindex(list(g.L8)).astype(int).to_dict() for c in g.COMPOSITIONS},
            label_donor_support={c: man[(c, s)].groupby("label").donor.nunique().reindex(list(g.L8)).astype(int).to_dict() for c in g.COMPOSITIONS})
    diff = (xq_full[:, cols].astype(np.float64) - xq_core[:, cols].astype(np.float64)).tocsr(); diff.eliminate_zeros()
    tq_core = np.asarray(xq_core.astype(np.float64).sum(axis=1)).ravel(); tq_full = np.asarray(xq_full.astype(np.float64).sum(axis=1)).ravel()
    info.update(utc_end=g.now(), status="PASS_MATERIALIZED",
        reference=dict(distinct_cells=len(ids), order="study in the B2 primary order, then cell_id ascending", genes=len(axis),
                       d_axis_genes_absent_from_full_object=int((~present).sum()), per_study=per_study, model_dictionary_support=dictionary),
        query=dict(cells=len(query), donors=int(query.donor_id.nunique()), label_counts=query.label.value_counts().reindex(list(g.L8)).astype(int).to_dict(),
                   cells_per_donor=stats(query.groupby("donor_id").size().to_numpy()), donors_supporting_each_label=query.groupby("label").donor_id.nunique().reindex(list(g.L8)).astype(int).to_dict(),
                   donors_with_all_8_labels=int((query.groupby("donor_id").label.nunique() == 8).sum()), assay_donors=query.groupby("assay").donor_id.nunique().to_dict(),
                   id_space="identical obs names in D (HLCA core) and B2 (HLCA full); mapped by cell_id; labels identical for every cell",
                   core_vs_full_object=dict(total_core_d_axis=stats(tq_core), total_full_on_d_axis=stats(tq_full),
                       core_mass_not_in_full=float(1 - tq_full.sum() / tq_core.sum()),
                       expression_universe_entries_differing=int(diff.nnz), expression_universe_cells_with_a_difference=int((np.diff(diff.indptr) > 0).sum()),
                       expression_universe_total_ratio_full_over_core=stats(tot_qf_u / tot_q_u))),
        expression_gene_universe=dict(rule="genes of the D axis that are on B2's shared axis (non-zero in >=1 eligible cell of each of the 8 B2 studies)",
                                      genes=int(len(cols)), b2_shared_genes=len(shared)),
        gate=dict(cells=n, source="first 64 rows of D lung_counts.h5ad"),
        files={str(p.relative_to(g.G1)): g.sha(p) for p in sorted(DATA.rglob("*")) if p.is_file()}, code_sha256=g.sha(__file__))
    g.write_new(DATA / "MATERIALIZED.json", info)
    print(json.dumps({k: v for k, v in info.items() if k != "files"}, indent=1))


if __name__ == "__main__":
    main()
