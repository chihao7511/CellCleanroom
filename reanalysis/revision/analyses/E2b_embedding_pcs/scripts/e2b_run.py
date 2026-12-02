import sys, os, json, time, hashlib, numpy as np, pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
REV=Path("/path/to/cellcleanroom_work/work/as_revision_20261102")
OUT=REV/"revision/E2b_embedding_pcs/results"; OUT.mkdir(parents=True,exist_ok=True)
E2=REV/"revision/E2_expression_factorial/results/fits"
J=REV/"revision/D_lung_encoders"; S=REV/"skin_annotation_production_v2/runs/skin34k_01"
MODEL={"geneformer":"geneformer_v1","scgpt":"scgpt_cp","uce4":"uce_4l","uce33":"uce_33l"}
CO={"blood":dict(label="AIFI_L3",asg=REV/"external_scale_v2/evaluation_freeze/frozen/assignments.csv.gz",
        job=lambda m: REV/"external_inference_v2/jobs"/("hiha64k_v1_"+m),
        stored=lambda rep,k: REV/"external_annotation_v2/arms"/rep/"fits"/f"AIFI_L3__donor{k}"/"predictions.csv.gz"),
    "skin":dict(label="Cell_type_granular_v2",asg=REV/"skin_encoder_bridge_v1/attempt01/master_assignments.csv",
        job=lambda m: REV/"skin_inference_v1/jobs"/("skin34k_v1_"+m),
        stored=lambda rep,k: S/"fits"/rep/f"donor{k}"/"Cell_type_granular_v2"/"predictions.csv"),
    "lung":dict(label="fine_label",asg=J/"data/lung/assignments.csv",
        job=lambda m: J/"runs"/("lung_"+m),
        stored=lambda rep,k: J/"results/probes/fits"/rep/f"donor{k}"/"fine_label"/"predictions.csv")}
cohort=sys.argv[1]; cfg=CO[cohort]
a=pd.read_csv(cfg["asg"],keep_default_na=False); a["cell_id"]=a.cell_id.astype(str)
y=a[cfg["label"]].astype(str).values; donor=a.donor_id.astype(str).values; fold=a.donor_fold.values
donors=sorted(set(donor))
def per_donor(pred):
    df=pd.DataFrame({"d":donor,"y":y,"ok":np.asarray(pred).astype(str)==y})
    mr=df.groupby(["d","y"]).ok.mean().groupby("d").mean().reindex(donors).values
    ac=df.groupby("d").ok.mean().reindex(donors).values
    return mr,ac
def read_pred(paths):
    p=pd.concat([pd.read_csv(f,keep_default_na=False,dtype=str) for f in paths])
    p=p.set_index("cell_id").reindex(a.cell_id); assert p.prediction.notna().all(), paths[0]
    if "true_label" in p: assert (p.true_label.values==y).all()
    return p.prediction.values
res={}
for rep in ["expression"]+list(MODEL): res[("stored",rep)]=per_donor(read_pred([cfg["stored"](rep,k) for k in range(4)]))
for sel in ["R1000","R5000"]:
    for r in ["G","Ps"]:
        res[("e2",f"log1p_cp10k-{sel}-{r}")]=per_donor(read_pred([E2/cohort/"grid"/f"log1p_cp10k-{sel}"/f"fold{k}"/r/cfg["label"]/"predictions.csv.gz" for k in range(4)]))
gate={f"{k[0]}:{k[1]}":round(float(v[0].mean()*100),2) for k,v in res.items()}
print("GATE (stored macro recall, compare with tables):",gate,flush=True)
flags=[]
for rep,m in MODEL.items():
    job=cfg["job"](m); inv=job/"invocations"/Path(json.load(open(job/"COMPLETE.json"))["invocation"]).name
    assert (job/"VERIFIED.json").exists()
    assert (inv/"embedding_cell_ids.txt").read_text().splitlines()==a.cell_id.tolist(), "order"
    X=np.asarray(np.load(inv/"embedding.npy",allow_pickle=False),dtype=np.float64); assert X.shape[0]==len(a) and np.isfinite(X).all()
    pred=np.empty(len(a),dtype=object)
    for k in range(4):
        t=time.time(); tr=fold!=k; te=fold==k
        s=StandardScaler().fit(X[tr]); p=PCA(n_components=50,svd_solver="full").fit(s.transform(X[tr]))
        Atr=p.transform(s.transform(X[tr])); Ate=p.transform(s.transform(X[te]))
        s2=StandardScaler().fit(Atr)
        clf=LogisticRegression(C=1.0,class_weight="balanced",solver="lbfgs",tol=1e-4,max_iter=1000,random_state=0).fit(s2.transform(Atr),y[tr])
        pred[te]=clf.predict(s2.transform(Ate)); it=int(clf.n_iter_.max())
        if it>=1000: flags.append((rep,k))
        print(cohort,rep,"fold",k,"dim",X.shape[1],"evr50",round(float(p.explained_variance_ratio_.sum()),3),"iters",it,"sec",round(time.time()-t,1),flush=True)
    pd.DataFrame({"cell_id":a.cell_id,"prediction":pred}).to_csv(OUT/f"pred_{cohort}_{rep}_Ps.csv.gz",index=False)
    res[("pc",rep)]=per_donor(pred)
rng=np.random.default_rng(20261129); idx=rng.integers(0,len(donors),size=(5000,len(donors)))
rows=[]
def add(name,ref,x,r,ep):
    d=(x-r)*100; b=d[idx].mean(1); lo,hi=np.percentile(b,[2.5,97.5])
    rows.append(dict(cohort=cohort,endpoint=ep,arm=name,reference=ref,arm_value=x.mean()*100,reference_value=r.mean()*100,difference=d.mean(),ci_low=lo,ci_high=hi,donors_arm_higher=int((d>0).sum()),donors=len(d)))
refs=[("stored","expression")]+[("e2",f"log1p_cp10k-{s}-{r}") for s in ["R1000","R5000"] for r in ["G","Ps"]]
for i,ep in enumerate(["macro_recall","accuracy"]):
    for rep in MODEL:
        add(f"{rep}_Ps",f"{rep}_full",res[("pc",rep)][i],res[("stored",rep)][i],ep)
        for rk in refs:
            add(f"{rep}_Ps","expr:"+rk[1],res[("pc",rep)][i],res[rk][i],ep)
            add(f"{rep}_full","expr:"+rk[1],res[("stored",rep)][i],res[rk][i],ep)
T=pd.DataFrame(rows); T.to_csv(OUT/f"e2b_contrasts_{cohort}.tsv",sep="\t",index=False)
pd.DataFrame({f"{k[0]}:{k[1]}:{ep}":v[i] for k,v in res.items() for i,ep in enumerate(["macro_recall","accuracy"])},index=donors).to_csv(OUT/f"e2b_per_donor_{cohort}.tsv",sep="\t")
json.dump(dict(cohort=cohort,gate=gate,nonconverged=flags),open(OUT/f"e2b_status_{cohort}.json","w"),indent=1)
pd.set_option("display.width",250); pd.set_option("display.max_rows",300)
print(T.round(2).to_string()); print("DONE",cohort)
