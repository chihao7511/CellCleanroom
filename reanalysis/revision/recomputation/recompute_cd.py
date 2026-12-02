import json, sys, numpy as np, pandas as pd
from pathlib import Path
R=Path("/path/to/cellcleanroom_work/work/revision")
D=R/"D_lung_encoders"; C=R/"C1_integration"
# ---------- D ----------
asg=pd.read_csv(D/"data/lung/assignments.csv")
print("cells",len(asg),"donors",asg.donor_id.nunique(),"fine",asg.fine_label.nunique(),"coarse",asg.coarse_label.nunique())
print("donor folds disjoint:", asg.groupby("donor_id").donor_fold.nunique().max()==1, "cells/donor", sorted(asg.donor_id.value_counts().unique()))
p0=pd.read_csv(D/"results/probes/fits/expression/donor0/fine_label/predictions.csv"); print(list(p0.columns), len(p0))
def score(rep, level, split="donor"):
    parts=[]
    for k in range(4):
        p=pd.read_csv(D/f"results/probes/fits/{rep}/{split}{k}/{level}/predictions.csv")
        parts.append((k,p))
    return parts
cols=list(p0.columns)
idc=[c for c in cols if "cell" in c.lower() or "row" in c.lower()][0]
pc=[c for c in cols if "pred" in c.lower()][0]
print("id col",idc,"pred col",pc)
key="cell_id" if idc=="cell_id" else "master_row"
def per_donor(rep, level):
    preds=[]
    for k in range(4):
        p=pd.read_csv(D/f"results/probes/fits/{rep}/donor{k}/{level}/predictions.csv")
        m=p[[idc,pc]].merge(asg[[key,"donor_id",level,"donor_fold"]],left_on=idc,right_on=key,how="left")
        assert m.donor_id.notna().all() and (m.donor_fold==k).all(), (rep,level,k)
        preds.append(m)
    m=pd.concat(preds); assert len(m)==27000 and m[key].is_unique
    m["ok"]=(m[pc].astype(str)==m[level].astype(str))
    rec=m.groupby(["donor_id",level]).ok.mean().groupby("donor_id").mean()
    return rec, m.ok.mean()
rng=np.random.default_rng(987654)
out={}
for level in ["fine_label","coarse_label"]:
    base,acc0=per_donor("expression",level); out[("expression",level)]=base
    print(level,"expression", round(base.mean()*100,2), "acc",round(acc0*100,2))
    for rep in ["geneformer","scgpt","uce4","uce33"]:
        r,acc=per_donor(rep,level); d=(r-base.reindex(r.index)).values
        idx=rng.integers(0,len(d),size=(5000,len(d))); bs=d[idx].mean(1)
        print(level,rep, round(r.mean()*100,2),"acc",round(acc*100,2),"diff",round(d.mean()*100,2),"my boot",np.round(np.percentile(bs,[2.5,97.5])*100,2), "donors better", int((d>0).sum()),"/",len(d))
# ---------- C1 ----------
L=pd.read_csv(C/"results/tables/C1_metrics_long.tsv",sep="\t")
print(sorted(L.metric.unique()))
