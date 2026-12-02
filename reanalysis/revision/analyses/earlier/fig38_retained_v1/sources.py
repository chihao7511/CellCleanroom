"""Read frozen artifacts only; export the observations or aggregates used in the panels."""
import csv
import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pymupdf as fitz

HERE = Path(__file__).resolve().parent
REV = HERE.parent
ROOT = REV.parents[1]
PORTAL = REV / "portal_originals_20261102"
MASTER = ROOT / "work/submission_repairs_v8_20261007/data_figures"
GEN = ROOT / "work/figure_model_sync_v8_20261005/Figures_v8"
EX = REV / "skin_exclusion_v1"
OV = REV / "group_overlap_v1"
SD = HERE / "source_data"
T = ["b_cell","myeloid","t_innate","gse84133_pancreas_donor_buffer","skin_epithelial_control",
     "plasma_b_gi_secondary_control","tabula_sapiens_skin","tabula_sapiens_endothelium_warning"]
GAN, TS = T[4], T[6]
N = dict(zip(T,["B cell","Myeloid","T / innate","Pancreas","Ganier (archive)","GI","TS skin","TS endothelium"]))
M = dict(counts="E",geneformer_counts="G",scgpt_cp_counts="S",uce_4l_counts="U4",uce_33l_counts="U33")
SP = ["random_cell","donor_heldout","tissue_heldout"]
PA = ["Random","Donor","Group"]
inputs = {}


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def bind(p, expected=None):
    h = sha(p)
    if expected is not None:
        assert h == expected, p
    inputs[str(p.relative_to(ROOT))] = h
    return h


def record(p, obj):
    p.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")


def j(p, expected=None):
    bind(p, expected)
    return json.loads(p.read_bytes())


def frame(p, expected, **kwargs):
    bind(p, expected)
    return pd.read_csv(p, **kwargs)


def write(name, df):
    df.to_csv(SD/(name+".csv"),index=False,lineterminator="\n")


def prepare():
    SD.mkdir(exist_ok=True)
    pm = pd.read_csv(PORTAL/"DOWNLOAD_MANIFEST.csv").set_index("filename")
    package = PORTAL/"CellCleanroom_Source_Data_v8.zip"
    bind(package, pm.loc[package.name,"sha256"])
    files = {3:"cohorts donor_label_counts occupancy",8:"cohorts excluded_labels fold_metrics group_label_support occupancy summary"}
    df, members, streams = {}, {}, {}
    with zipfile.ZipFile(package) as z:
        for num,names in files.items():
            fig = f"Figure{num:02}"
            pdf = PORTAL/(fig+".pdf")
            bind(pdf,pm.loc[pdf.name,"sha256"])
            with fitz.open(pdf) as doc:
                streamset = {hashlib.sha256(doc.xref_stream(x[0])).hexdigest() for x in doc[0].get_xobjects()}
            for l in ("abcdefghij" if num==3 else "abcdefgh"):
                old = MASTER/fig/"panels"/(l+".pdf")
                with fitz.open(old) as doc:
                    h = hashlib.sha256(doc[0].read_contents()).hexdigest()
                assert h in streamset,(fig,l)
                streams[f"{num}{l}"] = h
                bind(old)
                bind(old.with_suffix(".svg"))
            for name in names.split():
                member=f"CellCleanroom_score_reproduction_v8/data/figures/{fig}/{name}.csv"
                raw=z.read(member)
                members[member]=hashlib.sha256(raw).hexdigest()
                bind(MASTER/fig/"source_data"/(name+".csv"),members[member])
                fresh=pd.read_csv(io.BytesIO(raw))
                if name in df:
                    pd.testing.assert_frame_equal(fresh,df[name])
                df[name]=fresh
    for path in [GEN/"build_remaining.py",GEN/"prepare_remaining.py",ROOT/"scripts/sync_model_panels_v8.py",
                 ROOT/"scripts/compact_data_figures_v8.py", REV/"manuscript_stage2/PENDING.md", OV/"RESULTS.md",
                 REV/"skin_corrected_independent_v1/ASSESSMENT.json"]:
        bind(path)
    excl=j(EX/"readout01/SOURCE_DATA_RECEIPT.json")
    verification=j(EX/"independent02/VERIFIED.json",excl["independent_receipt_sha256"])
    assert verification["status"]=="PASS_INDEPENDENT_PREDICTION_RECONSTRUCTION_ONLY"
    receipt=j(EX/"attempt01/COMPLETE.json",excl["primary_receipt_sha256"])
    replay=j(OV/"run01/INDEPENDENT_REPLAY.json")
    overlap=j(OV/"run01/COMPLETE.json",replay["complete_sha256"])
    group=frame(OV/"run01/per_group.csv",overlap["outputs"]["per_group.csv"])
    ov=frame(OV/"run01/per_task.csv",overlap["outputs"]["per_task.csv"]).set_index("task")
    f=frame(EX/"independent02/reconstructed_folds.csv",excl["independent_tables"]["reconstructed_folds.csv"],dtype={"group":str})
    cover=frame(EX/"readout01/closed_set_coverage_one_copy_per_task_split.csv",excl["tables"]["closed_set_coverage_one_copy_per_task_split.csv"])
    c=df["cohorts"].set_index("task").loc[T]
    sc=frame(EX/"attempt01/submitted_cohorts.csv",receipt["tables"]["submitted_cohorts.csv"]).set_index("task").loc[T]
    pd.testing.assert_frame_equal(c,sc[c.columns])
    assert (sc.retained==(sc.index!=GAN)).all() and c.cells.sum()==43354
    o=df["occupancy"]
    donor=frame(EX/"attempt01/donor_points_rows.csv",receipt["tables"]["donor_points_rows.csv"],
                usecols=["task","donor_id","retained"])
    for t in T:
        co,oc=c.loc[t],o[o.task==t]
        assert len(oc)==co.donors*co.nominal_groups and not oc.duplicated(["donor_index","group_index"]).any()
        for name in ["donor","group"]:
            assert not oc[[name,name+"_index"]].drop_duplicates().duplicated(name).any()
            assert not oc[[name,name+"_index"]].drop_duplicates().duplicated(name+"_index").any()
        assert len(oc.donor.unique())==co.donors and oc.n.sum()==co.cells
        assert set(donor[donor.task==t].donor_id).issubset(oc.donor)
        count=f[(f.task==t)&(f.method=="counts")]
        assert count[count.split==SP[1]].group.nunique()==co.evaluated_donors
        assert count[count.split==SP[2]].group.nunique()==co.evaluated_groups
        if t!=GAN:
            assert tuple(ov.loc[t,["retained_group_folds","recorded_groups"]])==(co.evaluated_groups,co.nominal_groups)
    assert len(ov)==7 and GAN not in ov.index and len(group)==40
    assert (ov.scored_cells==ov.scored_with_training_donor_id).sum()==5
    assert tuple(ov.loc[T[5],["scored_with_training_donor_id","scored_cells"]])==(1711,6377)
    assert tuple(ov.loc[T[3],["scored_with_training_donor_id","scored_cells"]])==(0,8569)
    write("context_group_overlap",ov.reset_index())
    rank=df["donor_label_counts"].groupby(["task","label"],as_index=False).n.sum().sort_values(["task","n","label"],ascending=[True,False,True])
    rank["label_rank"]=rank.groupby("task").cumcount()+1
    rank["cumulative_pct"]=100*rank.groupby("task").n.cumsum()/rank.task.map(c.cells)
    assert (rank.groupby("task").n.sum()==c.cells.sort_index()).all()
    write("3a_ranked_manifest_labels",rank)
    write("3b_i_recorded_occupancy",o.rename(columns={"donor":"source_id","donor_index":"source_id_index"}))
    inventory=c.rename(columns={"donors":"recorded_ids","evaluated_donors":"eligible_id_groups","evaluated_groups":"eligible_site_groups"}).copy()
    inventory["scope"]=["historical_eligibility_only" if t==GAN else "retained" for t in inventory.index]
    write("3j_8g_manifest_coverage",inventory.reset_index())

    r=f[f.retained].rename(columns={"all_test_accuracy":"all_accuracy"}).copy()
    assert GAN not in set(r.task) and set(r.method)==set(M)
    keys=["task","method","split"]
    assert not r.duplicated(keys+["group"]).any()
    ms=["accuracy","macro_recall","all_accuracy"]
    means=r.groupby(keys)[ms].mean()
    counts=r.groupby(keys).size()
    ref=df["summary"].query("task != @GAN").set_index(keys)
    assert means.index.equals(ref.sort_index().index) and len(means)==69 and (counts==ref.folds.sort_index()).all()
    err=(means-ref[ms]).abs().max().to_dict()
    assert max(err.values())<1e-12
    pairs=[(t,m) for t in T if t!=GAN for m in M if (t,m) in means.index.droplevel("split")]
    assert len(pairs)==23 and len(r)==551
    metric=means.copy()
    metric["folds"]=counts
    metric["accuracy_minus_macro_pp"]=100*(means.accuracy-means.macro_recall)
    metric=metric.loc[[(t,m,s) for t,m in pairs for s in SP]].reset_index()
    write("8a_retained_metric_contrast",metric)
    write("underlying_retained_folds",r[keys+["group","n_test","n_evaluated"]+ms])
    b=cover[cover.task==TS].set_index("split").loc[SP].reset_index()
    assert b.omitted_occurrences.tolist()==[4,33,25]
    assert (cover[cover.retained & (cover.task!=TS)].omitted_occurrences==0).all()
    write("8b_TS_excluded_occurrences",b)
    ts=r[r.task==TS].copy()
    # Denominator masks were audited at ID level upstream. Confirm each split/fold count here.
    for _,g in ts.groupby(["split","group"]):
        assert set(g.method)==set(M) and g.n_test.nunique()==g.n_evaluated.nunique()==1
    tc=metric[metric.task==TS].copy()
    tc["closed_minus_all_pp"]=100*(tc.accuracy-tc.all_accuracy)
    write("8c_TS_accuracy_denominators",tc[["method","split","folds","accuracy","all_accuracy","closed_minus_all_pp"]])
    exc=df["excluded_labels"].query("task==@TS and method=='counts'").groupby(["label","split"]).n.sum().unstack(fill_value=0)[SP]
    assert exc.sum().tolist()==[4,33,25]
    write("8d_TS_excluded_by_label",exc.reset_index())
    pancreas=r[(r.task==T[3]) & (r.method=="counts") & r.split.isin(SP[1:])]
    pivot=pancreas.pivot(index="group",columns="split",values="accuracy")
    assert len(pivot)==4 and np.array_equal(pivot[SP[1]],pivot[SP[2]])
    occ=o.query("task==@T[3] and n>0",engine="python")
    assert all(occ.donor==occ.group)
    write("8e_pancreas_expression",pancreas[["group","split","n_test","n_evaluated","accuracy"]])
    support=df["group_label_support"].query("task==@TS").copy()
    assert len(support)==100 and not support.duplicated(["group","label"]).any()
    support["support"]=np.where(support.test_n==0,"absent_from_test",np.where(support.train_n>0,"seen_in_training","unseen_in_training"))
    for name,g in support.groupby("group"):
        z=group[(group.task==TS)&(group.group==name)].iloc[0]
        assert (g.test_n.sum(),g[g.train_n>0].test_n.sum())==(z.test_cells,z.scored_cells)
    assert support[support.support=="unseen_in_training"].test_n.sum()==25
    write("8f_TS_label_support",support)
    gaps=[]
    for t in T:
        if t==GAN: continue
        x=means.loc[(t,"counts")]
        gaps.append(dict(task=t,accuracy_gap_pp=100*(x.loc[SP[0],"accuracy"]-x.loc[SP[2],"accuracy"]),
                         macro_recall_gap_pp=100*(x.loc[SP[0],"macro_recall"]-x.loc[SP[2],"macro_recall"])))
    gaps=pd.DataFrame(gaps)
    write("8h_expression_gaps",gaps)
    assert len(gaps)==7
    record(HERE/"SOURCE_BINDINGS.json",dict(workspace_files=inputs,submitted_zip_members=members,
            matched_panel_stream_sha256=streams,max_equal_fold_absolute_error_vs_submitted_v8=err,
            retained_folds=len(r),retained_task_method_pairs=len(pairs),recorded_group_folds=len(group),
            new_predictions=0,model_fits=0,ganier_performance_in_new_tables=False))
    return df, metric, gaps, inventory
