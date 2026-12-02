import json, numpy as np, pandas as pd
from pathlib import Path
C=Path("/path/to/cellcleanroom_work/work/revision/C1b_integration_lung")
L=pd.read_csv(C/"results/tables/C1b_metrics_long.tsv",sep="\t")
B=["silhouette_batch","ilisi_knn","kbet_per_label","graph_connectivity","pcr_comparison"]
O=["isolated_labels","nmi_ari_cluster_labels_leiden_nmi","nmi_ari_cluster_labels_leiden_ari","silhouette_label","clisi_knn"]
for (co,bk,lk),g in L.groupby(["cohort","batch_key","label_key"]):
    w=g.pivot(index="rep_id",columns="metric",values="value_full_cells")
    b=w[B].mean(1); o=w[O].mean(1); t=0.4*b+0.6*o
    d=max((b-w.agg_batch_primary).abs().max(),(o-w.agg_bio_primary).abs().max(),(t-w.agg_total_primary).abs().max())
    print(co,bk,lk,"reps",len(w),"NaN",int(w[B+O].isna().sum().sum()),"max agg diff",f"{d:.2e}")
    if bk=="donor_id" and lk=="fine_label":
        print(pd.DataFrame({"batch":b,"bio":o,"total":t}).round(3).sort_values("total",ascending=False).to_string())
        print("S3 (no PCR):",(0.4*w[[m for m in B if m!="pcr_comparison"]].mean(1)+0.6*o).round(3).to_dict())
# resample paired differences vs PCA, recomputed from raw resample metrics
Rs=pd.read_csv(C/"results/tables/C1b_resample_values_long.tsv",sep="\t"); print(list(Rs.columns))
g=Rs[(Rs.batch_key=="donor_id")&(Rs.label_key=="fine_label")]
rcol=[c for c in g.columns if "resample" in c and g[c].nunique()==20][0]; vcol=[c for c in g.columns if c.startswith("value")][0]
w=g.pivot_table(index=["rep_id",rcol],columns="metric",values=vcol)
tot=(0.4*w[B].mean(1)+0.6*w[O].mean(1)).unstack(rcol)
ref=tot.loc["expression_pca"]; har=tot.loc[[i for i in tot.index if i.startswith("expression_pca__harmony")][0]]
for r in tot.index:
    d=tot.loc[r]-ref; d2=har-tot.loc[r]
    print(f"{r:38s} vs PCA median {d.median():+.3f} pos {int((d>0).sum())}/20 | PCA+Harmony minus it: median {d2.median():+.3f} pos {int((d2>0).sum())}/20")
from sklearn.metrics import silhouette_samples
obs=pd.read_csv(C/"results/frozen_obs_lung.tsv",sep="\t"); lab=obs["fine_label"].astype(str).values
def ref(rep,metric): return L[(L.batch_key=="donor_id")&(L.label_key=="fine_label")&(L.rep_id==rep)&(L.metric==metric)].value_full_cells.iloc[0]
def pcr(X,batch):
    from sklearn.decomposition import PCA
    Xc=X-X.mean(0); k=min(50,X.shape[1]); p=PCA(n_components=k,svd_solver="full").fit(Xc); Z=p.transform(Xc)
    D=np.c_[np.ones(len(Z)),pd.get_dummies(batch).values.astype(float)[:,1:]]; r2=[]
    for j in range(k):
        y=Z[:,j]; beta=np.linalg.lstsq(D,y,rcond=None)[0]; r2.append(1-(y-D@beta).var()/y.var())
    return float((np.array(r2)*p.explained_variance_).sum()/p.explained_variance_.sum())
for rep in ["geneformer_v1__harmony__donor_id","expression_pca__harmony__donor_id","uce_4l__harmony__donor_id"]:
    X=np.load(C/f"reps/lung/{rep}.npy").astype(np.float64); assert len(X)==len(obs)
    s=silhouette_samples(X,lab,metric="euclidean")
    print(rep,X.shape,"silhouette_label sklearn",round((s.mean()+1)/2,6),"table",ref(rep,"silhouette_label"),"| PCR R2 mine",round(pcr(X,obs["donor_id"].astype(str).values),4),"table",ref(rep,"pcr_batch_r2_raw"))
print(sorted(L.metric.unique()))
