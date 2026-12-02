#!/usr/bin/env python
"""C2 step 05 - run the pre-specified analyses (PROTOCOL.md v1.0).

usage: 05_run.py <task> [n_workers]     task in {replogle_k562_essential, replogle_rpe1_essential, xline, norman}
Each worker process uses 1 BLAS thread; n_workers <= 16.
Writes results/per_perturbation/<task>.tsv.gz, results/lambda_inner_cv/<task>.tsv.gz, logs/05_run_<task>.json
"""
import os, sys
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[v] = "1"
import json, gzip, time, collections, itertools, traceback
import multiprocessing as mp
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import c2lib as L

TASK = sys.argv[1]
NW = min(int(sys.argv[2]) if len(sys.argv) > 2 else 16, 16)
REPEATS = (1, 2, 3, 4, 5)
KF = 5
ARM_CHUNK = 4
G = {}          # global state shared with forked workers


def chunks(lst, n):
    return [lst[i:i + n] for i in range(0, len(lst), n)] or [[]]


def get_arms(emb, names):
    out = []
    for a in names:
        if a == "expr_trainPCA10":
            out.append(L.ExprEmb(a, 10))
        elif a == "expr_trainPCA50":
            out.append(L.ExprEmb(a, 50))
        else:
            out.append(emb[a])
    return out


def inner_folds(job, genes_tr):
    kind, seed = job["inner"][0], job["inner"][1]
    n = len(genes_tr)
    if kind == "random":
        f = L.random_folds(n, seed, KF)
        return [(np.flatnonzero(f != k), np.flatnonzero(f == k)) for k in range(KF)]
    if kind == "grouped":
        f = L.grouped_folds(job["inner"][2], seed, KF)
        return [(np.flatnonzero(f != k), np.flatnonzero(f == k)) for k in range(KF) if (f == k).any() and (f != k).any()]
    if kind == "norman_double":          # singles always in inner training; folds over training doubles
        dbl = np.array([i for i, t in enumerate(genes_tr) if len(t) == 2]); sgl = np.array([i for i, t in enumerate(genes_tr) if len(t) == 1])
        f = L.random_folds(len(dbl), seed, KF)
        return [(np.sort(np.concatenate([sgl, dbl[f != k]])), dbl[f == k]) for k in range(KF)]
    if kind == "norman_gene":            # gene hold-out inside the training genes
        tg = sorted({g for t in genes_tr for g in t})
        f = L.random_folds(len(tg), seed, KF)
        out = []
        for k in range(KF):
            held = {g for g, ff in zip(tg, f) if ff == k}
            itr = np.array([i for i, t in enumerate(genes_tr) if not (set(t) & held)])
            ite = np.array([i for i, t in enumerate(genes_tr) if len(t) == 2 and (set(t) & held)])
            if len(ite) and len(itr) > 5:
                out.append((itr, ite))
        return out
    raise ValueError(kind)


def worker(job):
    t0 = time.time()
    try:
        A, B = G["ds"][job["train_ds"]], G["ds"][job["test_ds"]]
        tr, te = np.asarray(job["train_idx"]), np.asarray(job["test_idx"])
        genes_tr = [A.cond_genes[i] for i in tr]; genes_te = [B.cond_genes[i] for i in te]
        arms = get_arms(G["emb"][job["emb_ds"]], job["arms"])
        extra = {}
        if job.get("additive"):
            Ytr_map = {A.conds[i]: A.Y[i] for i in tr}
            extra["additive"] = np.stack([Ytr_map[t[0]] + Ytr_map[t[1]] if (t[0] in Ytr_map and t[1] in Ytr_map)
                                          else np.full(A.Y.shape[1], np.nan) for t in genes_te])
        if job.get("copy_same_gene"):
            extra["copy_same_gene"] = np.stack([A.Y[A.cond_index[B.conds[i]]] for i in te])
        rows = L.fit_eval(A.X[tr], A.ctrl, genes_tr, genes_te, B.Y[te], A.sym2row, arms, inner_folds(job, genes_tr),
                          B.top1000, want_ref=job.get("want_ref", False), extra_preds=extra if job.get("baselines", True) else None)
        if not job.get("baselines", True):
            rows = [r for r in rows if r["arm"] not in ("mean_baseline", "no_change")]
        out, lam_rows = [], []
        key = [job[k] for k in ("dataset", "split", "coverage")]
        for r in rows:
            for j, i in enumerate(te):
                out.append(key + [r["readout"], job["repeat"], job["fold"], r["arm"], B.conds[i], len(tr), len(te),
                                  r["lam"], r["l2_top1000"][j], r["pearson_top1000"][j], r["pearson_all"][j], r["mse_all"][j],
                                  job.get("extra", [""] * len(te))[j] if isinstance(job.get("extra"), list) else job.get("extra", "")])
            if "inner_mse" in r:
                lam_rows.append(key + [r["readout"], job["repeat"], job["fold"], r["arm"], len(tr), r["lam"]] + r["inner_mse"].tolist())
        return {"ok": True, "rows": out, "lam": lam_rows, "sec": time.time() - t0, "id": job["id"]}
    except Exception:
        return {"ok": False, "err": traceback.format_exc(), "id": job["id"], "sec": time.time() - t0,
                "desc": {k: job[k] for k in ("dataset", "split", "coverage", "repeat", "fold", "arms")}}


def make_jobs_single_dataset(ds, emb, splits, corum):
    """Replogle-type: every condition is a single-gene perturbation."""
    genes = [t[0] for t in ds.cond_genes]
    cov = {a: np.array([emb[a].covers(g) for g in genes]) for a in ("scgpt_cp", "geneformer_v1_10m", "uce_esm2_input")}
    cov["expr"] = np.array([g in ds.sym2row for g in genes])
    inter_fm = cov["scgpt_cp"] & cov["geneformer_v1_10m"] & cov["uce_esm2_input"]
    inter_all = inter_fm & cov["expr"]
    UCE = ["uce_esm2_input", "uce4l_token_encoder", "uce33l_token_encoder"]
    cov_sets = [("intersection_all", inter_all, L.FM_ARMS + L.EXPR_ARMS + L.RANDOM_ARMS, True),
                ("intersection_fm", inter_fm, L.FM_ARMS + L.RANDOM_ARMS, False),
                ("native:scgpt_cp", cov["scgpt_cp"], ["scgpt_cp"], False),
                ("native:geneformer_v1_10m", cov["geneformer_v1_10m"], ["geneformer_v1_10m"], False),
                ("native:uce", cov["uce_esm2_input"], UCE, False),
                ("native:expr", cov["expr"], L.EXPR_ARMS, True)]
    labels = {"group_strict": L.groups_strict(genes, corum), "group_primary": L.groups_primary(genes, corum)}
    jobs, design = [], {"n_conditions": len(genes), "coverage": {k: int(v.sum()) for k, v in cov.items()},
                        "intersection_fm": int(inter_fm.sum()), "intersection_all": int(inter_all.sum()), "folds": {}}
    fold_table = {}
    for split in splits:
        for rep in REPEATS:
            if split == "random":
                f = L.random_folds(len(genes), rep, KF)
            else:
                f = L.grouped_folds([labels[split][g] for g in genes], rep, KF)
            fold_table[(split, rep)] = f
            design["folds"][f"{split}|rep{rep}"] = np.bincount(f, minlength=KF).tolist()
            for cname, mask, arm_names, want_ref in cov_sets:
                for k in range(KF):
                    tr = np.flatnonzero(mask & (f != k)); te = np.flatnonzero(mask & (f == k))
                    if len(te) == 0 or len(tr) < 10:
                        continue
                    if split == "random":
                        inner = ("random", 1000 + 10 * rep + k)
                    else:
                        inner = ("grouped", 1000 + 10 * rep + k, [labels[split][genes[i]] for i in tr])
                    for ci, ch in enumerate(chunks(arm_names, ARM_CHUNK)):
                        jobs.append({"dataset": ds.name, "split": split, "coverage": cname, "repeat": rep, "fold": k,
                                     "train_ds": ds.name, "test_ds": ds.name, "emb_ds": ds.name, "train_idx": tr, "test_idx": te,
                                     "arms": ch, "want_ref": want_ref and ci == 0, "baselines": ci == 0, "inner": inner})
    return jobs, design, fold_table, labels


def main():
    t_start = time.time()
    corum = L.load_corum()
    os.makedirs(f"{L.C}/results/per_perturbation", exist_ok=True); os.makedirs(f"{L.C}/results/lambda_inner_cv", exist_ok=True)
    design = {"task": TASK}
    if TASK in ("replogle_k562_essential", "replogle_rpe1_essential"):
        ds = L.Dataset(TASK)
        G["ds"] = {TASK: ds}; G["emb"] = L.load_static_embeddings([ds])
        jobs, d, fold_table, labels = make_jobs_single_dataset(ds, G["emb"][TASK], ["random", "group_strict", "group_primary"], corum)
        design.update(d)
        with gzip.open(f"{L.C}/results/per_perturbation/{TASK}.folds.tsv.gz", "wt") as fh:
            keys = sorted(fold_table)
            fh.write("condition\tgroup_strict\tgroup_primary\t" + "\t".join(f"{s}|rep{r}" for s, r in keys) + "\n")
            for i, c in enumerate(ds.conds):
                fh.write(f"{c}\t{labels['group_strict'][c]}\t{labels['group_primary'][c]}\t" + "\t".join(str(fold_table[k][i]) for k in keys) + "\n")
    elif TASK == "xline":
        names = ["replogle_k562_essential", "replogle_rpe1_essential"]
        full = {n: L.Dataset(n) for n in names}
        shared = sorted(set(full[names[0]].gene_id) & set(full[names[1]].gene_id))
        G["ds"] = {n: L.Dataset(n, readout_ids=shared) for n in names}
        embf = L.load_static_embeddings([full[n] for n in names])      # embedding tables built from the full objects
        G["emb"] = embf
        shared_pert = sorted(set(full[names[0]].conds) & set(full[names[1]].conds))
        design.update({"n_shared_readout": len(shared), "n_shared_perturbed": len(shared_pert), "directions": {}})
        mism = 0
        for g in shared_pert:
            for a in L.FM_ARMS:
                ca, cb = embf[names[0]][a].covers(g), embf[names[1]][a].covers(g)
                if ca != cb or (ca and not np.array_equal(embf[names[0]][a].table[g], embf[names[1]][a].table[g])):
                    mism += 1
        design["fm_embedding_mismatch_between_lines_gene_arm_pairs"] = mism
        jobs = []
        fold_table = {rep: dict(zip(shared_pert, L.random_folds(len(shared_pert), rep, KF))) for rep in REPEATS}
        for a_name, b_name in ((names[0], names[1]), (names[1], names[0])):
            A, B = G["ds"][a_name], G["ds"][b_name]; emb = embf[a_name]
            fm_cov = lambda g: all(emb[x].covers(g) for x in ("scgpt_cp", "geneformer_v1_10m", "uce_esm2_input"))
            S_fm = [g for g in A.conds if fm_cov(g)]
            S_all = [g for g in S_fm if g in A.sym2row]
            sets = [("intersection_all", S_all, L.FM_ARMS + L.EXPR_ARMS + L.RANDOM_ARMS, True),
                    ("intersection_fm", S_fm, L.FM_ARMS + L.RANDOM_ARMS, False)]
            dname = f"{a_name}->{b_name}"
            design["directions"][dname] = {}
            for cname, S, arm_names, want_ref in sets:
                T = [g for g in S if g in B.cond_index]
                design["directions"][dname][cname] = {"n_train_pool": len(S), "n_test_genes": len(T)}
                Sidx = np.array([A.cond_index[g] for g in S]); 
                for ci, ch in enumerate(chunks(arm_names, ARM_CHUNK)):   # seen variant: one fit
                    jobs.append({"dataset": dname, "split": "xline_seen", "coverage": cname, "repeat": 0, "fold": 0,
                                 "train_ds": a_name, "test_ds": b_name, "emb_ds": a_name, "train_idx": Sidx,
                                 "test_idx": np.array([B.cond_index[g] for g in T]), "arms": ch, "want_ref": want_ref and ci == 0,
                                 "baselines": ci == 0, "inner": ("random", 1000), "copy_same_gene": ci == 0})
                for rep in REPEATS:
                    for k in range(KF):
                        held = {g for g in shared_pert if fold_table[rep][g] == k}
                        tr = np.array([A.cond_index[g] for g in S if g not in held])
                        te = np.array([B.cond_index[g] for g in T if g in held])
                        if len(te) == 0:
                            continue
                        for ci, ch in enumerate(chunks(arm_names, ARM_CHUNK)):
                            jobs.append({"dataset": dname, "split": "xline_unseen", "coverage": cname, "repeat": rep, "fold": k,
                                         "train_ds": a_name, "test_ds": b_name, "emb_ds": a_name, "train_idx": tr, "test_idx": te,
                                         "arms": ch, "want_ref": want_ref and ci == 0, "baselines": ci == 0,
                                         "inner": ("random", 1000 + 10 * rep + k)})
    elif TASK == "norman":
        ds = L.Dataset("norman")
        G["ds"] = {"norman": ds}; G["emb"] = L.load_static_embeddings([ds]); emb = G["emb"]["norman"]
        gcov = {a: {g for g in ds.pert_genes if emb[a].covers(g)} for a in ("scgpt_cp", "geneformer_v1_10m", "uce_esm2_input")}
        gcov["expr"] = {g for g in ds.pert_genes if g in ds.sym2row}
        g_fm = gcov["scgpt_cp"] & gcov["geneformer_v1_10m"] & gcov["uce_esm2_input"]; g_all = g_fm & gcov["expr"]
        UCE = ["uce_esm2_input", "uce4l_token_encoder", "uce33l_token_encoder"]
        cov_sets = [("intersection_all", g_all, L.FM_ARMS + L.EXPR_ARMS + L.RANDOM_ARMS, True),
                    ("native:scgpt_cp", gcov["scgpt_cp"], ["scgpt_cp"], False),
                    ("native:geneformer_v1_10m", gcov["geneformer_v1_10m"], ["geneformer_v1_10m"], False),
                    ("native:uce", gcov["uce_esm2_input"], UCE, False),
                    ("native:expr", gcov["expr"], L.EXPR_ARMS, True)]
        singles = [i for i, t in enumerate(ds.cond_genes) if len(t) == 1]; doubles = [i for i, t in enumerate(ds.cond_genes) if len(t) == 2]
        design.update({"n_single": len(singles), "n_double": len(doubles), "gene_coverage": {k: len(v) for k, v in gcov.items()},
                       "genes_intersection_all": len(g_all), "coverage_sets": {}})
        jobs = []
        for cname, gs, arm_names, want_ref in cov_sets:
            ok = lambda i: all(g in gs for g in ds.cond_genes[i])
            s_ok = [i for i in singles if ok(i)]; d_ok = [i for i in doubles if ok(i)]
            design["coverage_sets"][cname] = {"n_single": len(s_ok), "n_double": len(d_ok)}
            for rep in REPEATS:
                fs = dict(zip(singles, L.random_folds(len(singles), rep, KF)))
                fd = dict(zip(doubles, L.random_folds(len(doubles), rep, KF)))
                fg = dict(zip(ds.pert_genes, L.random_folds(len(ds.pert_genes), rep, KF)))
                for k in range(KF):
                    specs = []
                    specs.append(("single_random", [i for i in s_ok if fs[i] != k], [i for i in s_ok if fs[i] == k],
                                  ("random", 1000 + 10 * rep + k), False, ""))
                    specs.append(("double_random", s_ok + [i for i in d_ok if fd[i] != k], [i for i in d_ok if fd[i] == k],
                                  ("norman_double", 1000 + 10 * rep + k), True, ""))
                    held = {g for g in ds.pert_genes if fg[g] == k}
                    te = [i for i in d_ok if set(ds.cond_genes[i]) & held]
                    specs.append(("double_gene_holdout", [i for i in s_ok + d_ok if not (set(ds.cond_genes[i]) & held)], te,
                                  ("norman_gene", 1000 + 10 * rep + k), False,
                                  [f"n_unseen={len(set(ds.cond_genes[i]) & held)}" for i in te]))
                    for split, tr, te, inner, additive, extra in specs:
                        if len(te) == 0:
                            continue
                        for ci, ch in enumerate(chunks(arm_names, ARM_CHUNK)):
                            jobs.append({"dataset": "norman", "split": split, "coverage": cname, "repeat": rep, "fold": k,
                                         "train_ds": "norman", "test_ds": "norman", "emb_ds": "norman", "train_idx": np.array(tr),
                                         "test_idx": np.array(te), "arms": ch, "want_ref": want_ref and ci == 0, "baselines": ci == 0,
                                         "inner": inner, "additive": additive and ci == 0, "extra": extra})
    else:
        raise SystemExit("unknown task")

    for i, j in enumerate(jobs):
        j["id"] = i
    jobs.sort(key=lambda j: -len(j["train_idx"]) * max(len(j["arms"]), 1))      # heavy first
    print(f"{TASK}: {len(jobs)} jobs, {NW} workers", flush=True)
    hdr = ["dataset", "split", "coverage", "readout", "repeat", "fold", "arm", "condition", "n_train", "n_test_fold", "lam",
           "l2_top1000", "pearson_top1000", "pearson_all", "mse_all", "extra"]
    lhdr = ["dataset", "split", "coverage", "readout", "repeat", "fold", "arm", "n_train", "lam_selected"] + [f"inner_mse_lam{l:g}" for l in L.LAMBDAS]
    fails, secs, nrows = [], 0.0, 0
    fmt = lambda v: ("NA" if (isinstance(v, float) and np.isnan(v)) else (f"{v:.8g}" if isinstance(v, (float, np.floating)) else str(v)))
    with gzip.open(f"{L.C}/results/per_perturbation/{TASK}.tsv.gz", "wt", compresslevel=4) as fo, \
         gzip.open(f"{L.C}/results/lambda_inner_cv/{TASK}.tsv.gz", "wt") as fl, mp.get_context("fork").Pool(NW) as pool:
        fo.write("\t".join(hdr) + "\n"); fl.write("\t".join(lhdr) + "\n")
        for n_done, res in enumerate(pool.imap_unordered(worker, jobs, chunksize=1), 1):
            secs += res["sec"]
            if not res["ok"]:
                fails.append(res); print("FAIL", res["desc"], res["err"], flush=True); continue
            for r in res["rows"]:
                fo.write("\t".join(fmt(v) for v in r) + "\n")
            for r in res["lam"]:
                fl.write("\t".join(fmt(v) for v in r) + "\n")
            nrows += len(res["rows"])
            if n_done % 50 == 0 or n_done == len(jobs):
                print(f"{n_done}/{len(jobs)} jobs, {nrows} rows, wall {time.time() - t_start:.0f}s, cpu {secs:.0f}s", flush=True)
    design.update({"n_jobs": len(jobs), "n_failed_jobs": len(fails), "failed": [{"desc": f["desc"], "err": f["err"][-800:]} for f in fails],
                   "rows": nrows, "wall_seconds": round(time.time() - t_start, 1), "cpu_seconds_workers": round(secs, 1), "n_workers": NW,
                   "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "numpy": np.__version__,
                   "per_perturbation_sha256": L.sha256(f"{L.C}/results/per_perturbation/{TASK}.tsv.gz")})
    json.dump(design, open(f"{L.C}/logs/05_run_{TASK}.json", "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print("RUN_DONE", TASK, "failed jobs:", len(fails), flush=True)


if __name__ == "__main__":
    main()
