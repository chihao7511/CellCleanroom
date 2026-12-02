"""G1 gate B / third expression arm: B2's own recipe, refitted with B2's frozen code on B2's selected counts.

For each of the ten primary L8 panels: B2's normalize / fit_reference / predict (functions of the frozen
B2 script 04_run_transfer.py, loaded unmodified by path, SHA-256 pinned; 8 threads, B2's interpreter envs/B),
predictions for all 89,004 L8 query cells exactly as B2 produced them, compared cell by cell with B2's stored
prediction files. The predictions of the 19,757 G1 query cells are stored as arm `expr_B2recipe`.
No score against the true labels is computed here.
Pass: for every unit, the selected-gene hash equals B2's and no prediction differs on the G1 query cells (PASS_EXACT);
PASS_WITHIN_TOLERANCE if the gene hash is equal and at most 20 of the 19,757 predictions (0.1 %) differ in any unit.
Usage: <envs/B python> -I -B scripts/03_gate_b2.py   (pinned to 8 cores by the caller)"""
import hashlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
G1 = HERE.parent
R = G1.parent
B2 = R / "B2_lung_reference_transfer"
RUN_TRANSFER_SHA = "70418305d3310b4bf543270a6f5e9594f1dfc4d7a5734260ff1ea218d6452e59"      # B2 FREEZE.json
B2_COMMON_SHA = "3565b3241bcb70c9726b302396f30e491e0e1dd699efd67a61f26b9180990789"
REFERENCES = ("Misharin_Budinger_2018", "Lafyatis_Rojas_2019", "Teichmann_Meyer_2019", "Meyer_2021", "Schiller_2021")
TOLERANCE_CELLS = 20
sys.dont_write_bytecode = True


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def main():
    protocol = json.load(open(G1 / "PROTOCOL.sha256.json"))
    assert sha(G1 / "PROTOCOL.md") == protocol["sha256"], "PROTOCOL.md changed after hashing"
    out = G1 / "results/gate_b2"
    fits = G1 / "results/fits/expr_B2recipe"
    out.mkdir(parents=True, exist_ok=False)
    fits.mkdir(parents=True, exist_ok=False)
    path = B2 / "scripts/04_run_transfer.py"
    assert sha(path) == RUN_TRANSFER_SHA and sha(B2 / "scripts/b2_common.py") == B2_COMMON_SHA, "B2 frozen code changed"
    sys.path.insert(0, str(B2 / "scripts"))
    spec = importlib.util.spec_from_file_location("b2_run_transfer", path)        # sets the four thread variables to 8, as in B2
    b2 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(b2)
    import numpy as np, pandas as pd, scipy, sklearn
    from scipy import sparse
    from threadpoolctl import threadpool_info
    assert b2.THREADS == 8 and all(os.environ[k] == "8" for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"))
    versions = dict(python=sys.version.split()[0], sklearn=sklearn.__version__, numpy=np.__version__, scipy=scipy.__version__, pandas=pd.__version__)
    started = json.load(open(B2 / "results/RUN_STARTED.json"))
    assert versions == started["versions"], "Interpreter differs from the B2 run: " + json.dumps(versions)
    inputs = json.load(open(B2 / "results/INPUTS.json"))
    panels = json.load(open(B2 / "results/panels/PANELS.json"))
    index = {(p["label_set"], p["composition"], p["reference"]): p for p in panels["panels"]}
    genes = open(B2 / "data/selected/genes.txt").read().split()
    labels = b2.LABELSETS["L8"]
    code = {l: i for i, l in enumerate(labels)}
    X, where = {}, {}
    for s in (b2.QUERY,) + REFERENCES:
        p = B2 / "data/selected" / (s + ".counts.npz")
        assert sha(p) == inputs["studies"][s]["counts_sha256"]
        X[s] = b2.normalize(sparse.load_npz(p))
        cells = pd.read_csv(B2 / "data/selected" / (s + ".cells.tsv.gz"), sep="\t", dtype={"cell_id": str})
        where[s] = pd.Series(np.arange(len(cells)), index=cells.cell_id)
    qinfo = panels["composition"]["L8"]["query"]
    assert sha(B2 / "results/panels" / qinfo["manifest"]) == qinfo["sha256"]
    qman = pd.read_csv(B2 / "results/panels" / qinfo["manifest"], dtype={"cell_id": str, "donor": str})
    xq = X[b2.QUERY][where[b2.QUERY].loc[qman.cell_id].to_numpy()]
    g1q = pd.read_csv(G1 / "data/query/query_cells.csv", dtype=str)
    pos = pd.Series(np.arange(len(qman)), index=qman.cell_id).loc[g1q.cell_id].to_numpy()
    assert (qman.label.to_numpy()[pos] == g1q.label.to_numpy()).all()
    rows = []
    for comp in ("native", "matched"):
        for ref in REFERENCES:
            tag = "L8_%s_%s" % (comp, ref)
            p = index[("L8", comp, ref)]
            mpath = B2 / "results/panels" / p["manifest"]
            assert sha(mpath) == p["sha256"]
            man = pd.read_csv(mpath, dtype={"cell_id": str, "donor": str})
            t0 = time.time()
            chosen, pca, clf = b2.fit_reference(X[ref][where[ref].loc[man.cell_id].to_numpy()], man.label.to_numpy(), genes)
            assert list(clf.classes_) == sorted(labels)
            pred = b2.predict(chosen, pca, clf, xq)
            seconds = time.time() - t0
            record = json.load(open(B2 / "results/fits" / (tag + ".json")))
            spath = B2 / "results/predictions" / (tag + "__query.csv.gz")
            assert sha(spath) == record["query_predictions_sha256"], "B2 stored predictions changed: " + tag
            stored = pd.read_csv(spath, dtype=str)
            assert stored.cell_id.tolist() == qman.cell_id.tolist() and stored.y_true.tolist() == qman.label.tolist()
            gene_hash = b2.rank("ordered-json-ids-v1", json.dumps([genes[i] for i in chosen], separators=(",", ":")))
            differ_all = int((stored.y_pred.to_numpy() != pred).sum())
            differ_g1 = int((stored.y_pred.to_numpy()[pos] != pred[pos]).sum())
            codes = np.array([code[v] for v in pred[pos]], dtype=np.int8)
            npz = fits / f"{comp}__{ref}.npz"
            np.savez_compressed(npz, pred=codes)
            marker = dict(binding=dict(arm="expr_B2recipe", composition=comp, reference=ref), protocol_sha256=protocol["sha256"],
                train_cells=int(len(man)), query_cells=int(len(pos)), features=50, iterations=int(np.max(clf.n_iter_)), converged=True,
                b2_iterations=record["lbfgs_iterations"], selected_genes_sha256=gene_hash, selected_genes_equal_b2=gene_hash == record["selected_genes_sha256"],
                predictions_differing_from_b2_all_89004=differ_all, predictions_differing_from_b2_g1_query=differ_g1,
                seconds=round(seconds, 1), threads=8, cpus=sorted(os.sched_getaffinity(0)), versions=versions, npz_sha256=sha(npz),
                code_sha256=sha(__file__), b2_run_transfer_sha256=RUN_TRANSFER_SHA, finished_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
            with open(fits / f"{comp}__{ref}.json", "x") as f:
                json.dump(marker, f, indent=1); f.write("\n")
            rows.append(dict(composition=comp, reference=ref, query_cells_b2=len(qman), query_cells_g1=len(pos), selected_genes_equal_b2=marker["selected_genes_equal_b2"],
                iterations=marker["iterations"], b2_iterations=record["lbfgs_iterations"], predictions_differing_all_89004=differ_all, predictions_differing_g1_query=differ_g1))
            print("UNIT", tag, rows[-1], flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(out / "gate_b2.tsv", sep="\t", index=False)
    genes_ok = bool(table.selected_genes_equal_b2.all())
    worst = int(table.predictions_differing_g1_query.max())
    status = "PASS_EXACT" if genes_ok and worst == 0 else ("PASS_WITHIN_TOLERANCE" if genes_ok and worst <= TOLERANCE_CELLS else "FAIL")
    with open(out / "GATE.json", "x") as f:
        json.dump(dict(status=status, utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), units=len(rows), tolerance_cells=TOLERANCE_CELLS,
            max_predictions_differing_g1_query=worst, max_predictions_differing_all_89004=int(table.predictions_differing_all_89004.max()),
            all_selected_gene_sets_equal_b2=genes_ok, all_iteration_counts_equal_b2=bool((table.iterations == table.b2_iterations).all()),
            threads=8, threadpools=[dict(api=t.get("user_api"), lib=t.get("internal_api"), threads=t.get("num_threads")) for t in threadpool_info()],
            versions=versions, interpreter=sys.executable, table_sha256=sha(out / "gate_b2.tsv"), code_sha256=sha(__file__), protocol_sha256=protocol["sha256"],
            scores_computed=False), f, indent=1)
        f.write("\n")
    print("GATE", status, flush=True)
    sys.exit(0 if status.startswith("PASS") else 3)


if __name__ == "__main__":
    main()
