# Independent re-implementation of three blood cells of E2 (no code shared with E2 scripts).
# cells: log1p(CP10K), raw-variance top N genes (training fold), [G: standardized genes | Ps: 50 PCs of standardized genes]
import sys, time, json, numpy as np, pandas as pd, anndata as ad, scipy.sparse as sp
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
R="/path/to/cellcleanroom_work/work/as_revision_20261102"
out=R+"/revision/lead_recheck/e2_recheck"
import os; os.makedirs(out,exist_ok=True)
a=ad.read_h5ad(R+"/external_scale_v2/selected_inputs/hiha_age_sex64_v2/full_counts.h5ad")
asg=pd.read_csv(R+"/external_scale_v2/evaluation_freeze/frozen/assignments.csv.gz")
print("adata",a.shape,"asg",asg.shape,flush=True)
if "cell_id" in a.obs.columns: ids=a.obs["cell_id"].astype(str).values
else: ids=a.obs_names.astype(str).values
pos=pd.Series(np.arange(a.n_obs),index=ids)
order=pos.reindex(asg.cell_id.astype(str)).values
assert not np.isnan(order).any(); order=order.astype(int)
X=sp.csr_matrix(a.X)[order].astype(np.float64)
assert np.allclose(X.data,np.round(X.data)), "not raw counts"
lib=np.asarray(X.sum(1)).ravel()
y=asg.AIFI_L3.astype(str).values; donor=asg.donor_id.astype(str).values; fold=asg.donor_fold.values
print("cells",X.shape,"donors",len(set(donor)),"labels",len(set(y)),"folds",sorted(set(fold)),flush=True)
Xn=sp.diags(1e4/lib)@X; Xn.data=np.log1p(Xn.data); Xn=Xn.tocsc()
Xc=X.tocsc()
def panel(tr,n):
    S=Xc[tr]; m=np.asarray(S.mean(0)).ravel(); m2=np.asarray(S.multiply(S).mean(0)).ravel()
    v=m2-m*m
    return np.sort(np.argsort(-v,kind="stable")[:n])
cells=[("R1000","Ps"),("R5000","Ps"),("R1000","G")]
if len(sys.argv)>1: cells=[tuple(c.split(":")) for c in sys.argv[1].split(",")]
pred={c:np.empty(len(y),dtype=object) for c in cells}
for k in sorted(set(fold)):
    tr=np.where(fold!=k)[0]; te=np.where(fold==k)[0]
    for (sel,rep) in cells:
        t=time.time(); n=int(sel[1:]); g=panel(tr,n)
        A=Xn[:,g].toarray(); s=StandardScaler().fit(A[tr]); Atr=s.transform(A[tr]); Ate=s.transform(A[te])
        if rep=="Ps":
            p=PCA(n_components=50,svd_solver="full").fit(Atr)   # E2 used covariance_eigh; this is LAPACK SVD
            Atr=p.transform(Atr); Ate=p.transform(Ate)
            s2=StandardScaler().fit(Atr); Atr=s2.transform(Atr); Ate=s2.transform(Ate)
        clf=LogisticRegression(C=1.0,class_weight="balanced",solver="lbfgs",tol=1e-4,max_iter=1000,random_state=0).fit(Atr,y[tr])
        pred[(sel,rep)][te]=clf.predict(Ate)
        print("fold",k,sel,rep,"iters",int(clf.n_iter_.max()),"sec",round(time.time()-t,1),flush=True)
res={}
for c in cells:
    df=pd.DataFrame({"donor":donor,"y":y,"ok":pred[c]==y})
    rec=df.groupby(["donor","y"]).ok.mean().groupby("donor").mean()
    res[":".join(c)]={"macro_recall_per_donor":float(rec.mean()*100),"accuracy":float(df.ok.mean()*100)}
    pd.DataFrame({"cell_id":asg.cell_id,"pred":pred[c]}).to_csv(f"{out}/pred_blood_{c[0]}_{c[1]}.csv.gz",index=False)
    rec.to_csv(f"{out}/per_donor_blood_{c[0]}_{c[1]}.csv")
    # recall by label frequency
    freq=pd.Series(y).value_counts(); lab=df.groupby("y").ok.mean()
    q=pd.qcut(freq.rank(method="first"),3,labels=["rare","mid","common"])
    res[":".join(c)]["pooled_label_recall_by_frequency_tertile"]={k:float(lab[q[q==k].index].mean()*100) for k in ["rare","mid","common"]}
    print(c,res[":".join(c)],flush=True)
json.dump(res,open(out+"/lead_recheck_e2_blood.json","w"),indent=1)
print("DONE")
