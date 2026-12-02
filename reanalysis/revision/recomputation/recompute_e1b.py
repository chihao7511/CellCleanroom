# Lead's independent check of E1b (blood): expression arm log1p(CP10K) -> top 5,000 raw-variance genes -> scale -> 50 PCs -> scale -> LR.
# (1) kNN k=15 at full size (standardized PCs, unscaled PCs) vs UCE-33L; (2) donor axis 1/8 (10 orders) and 1/4 (3 orders). Own code only.
import json, hashlib, math, numpy as np, pandas as pd, anndata as ad, scipy.sparse as sp
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
REV=Path("/path/to/cellcleanroom_work/work/as_revision_20261102")
a=pd.read_csv(REV/"external_scale_v2/evaluation_freeze/frozen/assignments.csv.gz",keep_default_na=False); a["cell_id"]=a.cell_id.astype(str)
y=a.AIFI_L3.astype(str).values; donor=a.donor_id.astype(str).values; fold=a.donor_fold.values; donors=sorted(set(donor))
d=ad.read_h5ad(REV/"external_scale_v2/selected_inputs/hiha_age_sex64_v2/full_counts.h5ad"); assert d.obs_names.tolist()==a.cell_id.tolist()
X=sp.csr_matrix(d.X).astype(np.float64); lib=np.asarray(X.sum(1)).ravel(); Xn=sp.diags(1e4/lib)@X; Xn.data=np.log1p(Xn.data); Xn=Xn.tocsc(); Xc=X.tocsc()
job=REV/"external_inference_v2/jobs/hiha64k_v1_uce_33l"; inv=job/"invocations"/Path(json.load(open(job/"COMPLETE.json"))["invocation"]).name
assert (inv/"embedding_cell_ids.txt").read_text().splitlines()==a.cell_id.tolist()
E=np.asarray(np.load(inv/"embedding.npy"),dtype=np.float64)
def panel(tr,n=5000):
    S=Xc[tr]; m=np.asarray(S.mean(0)).ravel(); v=np.asarray(S.multiply(S).mean(0)).ravel()-m*m
    return np.sort(np.argsort(-v,kind="stable")[:n])
def mr(pred):
    df=pd.DataFrame({"d":donor,"y":y,"ok":np.asarray(pred).astype(str)==y}); return df.groupby(["d","y"]).ok.mean().groupby("d").mean().reindex(donors).values
def pcs(tr,te):
    g=panel(tr); s=StandardScaler().fit(Xn[tr][:,g].toarray()); Atr=s.transform(Xn[tr][:,g].toarray()); Ate=s.transform(Xn[te][:,g].toarray())
    p=PCA(n_components=50,svd_solver="full").fit(Atr); return p.transform(Atr),p.transform(Ate)
lr=lambda: LogisticRegression(C=1.0,class_weight="balanced",solver="lbfgs",tol=1e-4,max_iter=1000,random_state=0)
out={}
# (2) donor axis first (cheap)
for frac,den,orders in [("1of8",8,range(10)),("1of4",4,range(3))]:
    res=[]
    for o in orders:
        pe=np.empty(len(y),dtype=object); pu=np.empty(len(y),dtype=object)
        for k in range(4):
            trd=sorted(set(donor[fold!=k])); rank=sorted(trd,key=lambda x:(hashlib.sha256(f"E1-donor-order|blood|fold{k}|order{o}|{x}".encode()).hexdigest(),x))
            keep=set(rank[:math.ceil(len(trd)/den)]); tr=np.where(np.isin(donor,list(keep)))[0]; te=np.where(fold==k)[0]
            Ptr,Pte=pcs(tr,te); s=StandardScaler().fit(Ptr); pe[te]=lr().fit(s.transform(Ptr),y[tr]).predict(s.transform(Pte))
            s2=StandardScaler().fit(E[tr]); pu[te]=lr().fit(s2.transform(E[tr]),y[tr]).predict(s2.transform(E[te]))
        e=mr(pe); u=mr(pu); res.append((e.mean(),u.mean(),(u-e).mean())); print(frac,"order",o,[round(float(x),4) for x in res[-1]],flush=True)
    r=np.array(res); out["size_"+frac]={"n_orders":len(res),"expression_r5000ps":float(r[:,0].mean()),"uce33":float(r[:,1].mean()),"diff_mean":float(r[:,2].mean()),"diff_min":float(r[:,2].min()),"diff_max":float(r[:,2].max())}
    print(out["size_"+frac],flush=True)
# (1) kNN at full size
P={k:np.empty(len(y),dtype=object) for k in ["expr_stdpc","expr_rawpc","uce33_std","uce33_raw"]}
for k in range(4):
    tr=np.where(fold!=k)[0]; te=np.where(fold==k)[0]; Ptr,Pte=pcs(tr,te); s=StandardScaler().fit(Ptr); s2=StandardScaler().fit(E[tr])
    for name,(tr_,te_) in {"expr_stdpc":(s.transform(Ptr),s.transform(Pte)),"expr_rawpc":(Ptr,Pte),"uce33_std":(s2.transform(E[tr]),s2.transform(E[te])),"uce33_raw":(E[tr],E[te])}.items():
        P[name][te]=KNeighborsClassifier(n_neighbors=15,algorithm="brute",metric="euclidean",weights="uniform").fit(tr_,y[tr]).predict(te_)
    print("knn fold",k,"done",flush=True)
M={n:mr(v) for n,v in P.items()}
for n,v in M.items(): out["knn15_"+n]=float(v.mean())
out["knn15_diff_std"]=float((M["uce33_std"]-M["expr_stdpc"]).mean()); out["knn15_diff_conv"]=float((M["uce33_raw"]-M["expr_rawpc"]).mean())
print({k:(round(v,4) if isinstance(v,float) else v) for k,v in out.items()})
json.dump(out,open(REV/"revision/lead_recheck/lead_recheck_e1b_blood.json","w"),indent=1); print("DONE")
