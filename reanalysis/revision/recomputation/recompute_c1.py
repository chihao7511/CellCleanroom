import json, numpy as np, pandas as pd
from pathlib import Path
C=Path("/path/to/cellcleanroom_work/work/revision/C1_integration")
L=pd.read_csv(C/"results/tables/C1_metrics_long.tsv",sep="\t")
B=["silhouette_batch","ilisi_knn","kbet_per_label","graph_connectivity","pcr_comparison"]
O=["isolated_labels","nmi_ari_cluster_labels_leiden_nmi","nmi_ari_cluster_labels_leiden_ari","silhouette_label","clisi_knn"]
mx=0
for (co,bk,lk),g in L.groupby(["cohort","batch_key","label_key"]):
    w=g.pivot(index="rep_id",columns="metric",values="value_full_cells")
    b=w[B].mean(1); o=w[O].mean(1); t=0.4*b+0.6*o
    d=max((b-w.agg_batch_primary).abs().max(),(o-w.agg_bio_primary).abs().max(),(t-w.agg_total_primary).abs().max()); mx=max(mx,d)
    print(co,bk,lk,"reps",len(w),"NaN",int(w[B+O].isna().sum().sum()),"max agg diff",f"{d:.2e}")
print("overall max aggregate difference",mx)
# independent silhouette_label, skin expression_pca, fine labels, with scikit-learn
from sklearn.metrics import silhouette_samples
obs=pd.read_csv(C/"results/frozen_obs_skin.tsv",sep="\t")
X=np.load(C/"reps/skin/expression_pca.npy"); print(X.shape, len(obs), [c for c in obs.columns][:12])
lab=obs["Cell_type_granular_v2"].astype(str).values
s=silhouette_samples(X.astype(np.float64),lab,metric="euclidean")
mine=(s.mean()+1)/2
ref=L[(L.cohort=="skin")&(L.batch_key=="donor_id")&(L.label_key=="Cell_type_granular_v2")&(L.rep_id=="expression_pca")&(L.metric=="silhouette_label")].value_full_cells.iloc[0]
print("silhouette_label skin PCA: sklearn",round(mine,6),"table",ref)
X=np.load(C/"reps/skin/uce_4l__harmony__donor_id.npy"); s=silhouette_samples(X.astype(np.float64),lab,metric="euclidean")
ref=L[(L.cohort=="skin")&(L.batch_key=="donor_id")&(L.label_key=="Cell_type_granular_v2")&(L.rep_id=="uce_4l__harmony__donor_id")&(L.metric=="silhouette_label")].value_full_cells.iloc[0]
print("silhouette_label skin UCE4+Harmony: sklearn",round((s.mean()+1)/2,6),"table",ref)
# PCR raw R2 independent: variance-weighted R2 of batch on PCs of the representation
def pcr(X,batch):
    from sklearn.decomposition import PCA
    Xc=X-X.mean(0); k=min(50,X.shape[1]); p=PCA(n_components=k,svd_solver="full").fit(Xc); Z=p.transform(Xc)
    Dm=pd.get_dummies(batch).values.astype(float); r2=[]
    for j in range(k):
        y=Z[:,j]; beta,_,_,_=np.linalg.lstsq(np.c_[np.ones(len(y)),Dm[:,1:]],y,rcond=None); res=y-np.c_[np.ones(len(y)),Dm[:,1:]]@beta
        r2.append(1-res.var()/y.var())
    return float((np.array(r2)*p.explained_variance_).sum()/p.explained_variance_.sum())
X=np.load(C/"reps/skin/expression_pca.npy").astype(np.float64)
ref=L[(L.cohort=="skin")&(L.batch_key=="donor_id")&(L.label_key=="Cell_type_granular_v2")&(L.rep_id=="expression_pca")&(L.metric=="pcr_batch_r2_raw")].value_full_cells.iloc[0]
print("PCR R2 skin PCA donor: mine",round(pcr(X,obs["donor_id"].astype(str).values),4),"table",ref)
print(json.dumps(json.load(open(C/"DEVIATIONS.json")))[:1500])
