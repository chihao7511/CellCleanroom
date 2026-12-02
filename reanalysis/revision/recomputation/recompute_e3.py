# Lead's independent check of E3 (blood, scGPT mask): expression baseline on counts masked to scGPT's per-cell input.
# Own pipeline code; only the stored mask file is shared with E3. Primary variant: library size from masked counts.
import json, numpy as np, pandas as pd, anndata as ad, scipy.sparse as sp
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
REV=Path("/path/to/cellcleanroom_work/work/as_revision_20261102")
a=pd.read_csv(REV/"external_scale_v2/evaluation_freeze/frozen/assignments.csv.gz",keep_default_na=False); a["cell_id"]=a.cell_id.astype(str)
y=a.AIFI_L3.astype(str).values; donor=a.donor_id.astype(str).values; fold=a.donor_fold.values; donors=sorted(set(donor))
d=ad.read_h5ad(REV/"external_scale_v2/selected_inputs/hiha_age_sex64_v2/full_counts.h5ad"); assert d.obs_names.tolist()==a.cell_id.tolist()
X=sp.csr_matrix(d.X).astype(np.float64)
M=sp.load_npz(REV/"revision/E3_input_truncation/results/masks/mask_scgpt_cp_blood.npz").tocsr()
print("mask shape",M.shape,"X shape",X.shape,flush=True)
Xm=X.multiply(M.astype(bool)).tocsr(); Xm.eliminate_zeros()
share=np.asarray(Xm.sum(1)).ravel()/np.asarray(X.sum(1)).ravel(); print("median count share in mask",np.median(share),flush=True)
lib=np.asarray(Xm.sum(1)).ravel(); lib[lib==0]=1.0
Xn=sp.diags(1e4/lib)@Xm; Xn.data=np.log1p(Xn.data); Xn=Xn.tocsc(); Xc=Xm.tocsc()
def panel(tr,n):
    S=Xc[tr]; m=np.asarray(S.mean(0)).ravel(); v=np.asarray(S.multiply(S).mean(0)).ravel()-m*m
    return np.sort(np.argsort(-v,kind="stable")[:n])
def mr(pred):
    df=pd.DataFrame({"d":donor,"y":y,"ok":np.asarray(pred).astype(str)==y}); return df.groupby(["d","y"]).ok.mean().groupby("d").mean().reindex(donors).values
lr=lambda: LogisticRegression(C=1.0,class_weight="balanced",solver="lbfgs",tol=1e-4,max_iter=1000,random_state=0)
out={}
for cfg in ["P","S"]:
    pred=np.empty(len(y),dtype=object)
    for k in range(4):
        tr=np.where(fold!=k)[0]; te=np.where(fold==k)[0]; g=panel(tr,1000 if cfg=="P" else 5000)
        A_tr=Xn[tr][:,g].toarray(); A_te=Xn[te][:,g].toarray(); s=StandardScaler().fit(A_tr); A_tr=s.transform(A_tr); A_te=s.transform(A_te)
        if cfg=="S":
            p=PCA(n_components=50,svd_solver="full").fit(A_tr); A_tr=p.transform(A_tr); A_te=p.transform(A_te); s2=StandardScaler().fit(A_tr); A_tr=s2.transform(A_tr); A_te=s2.transform(A_te)
        pred[te]=lr().fit(A_tr,y[tr]).predict(A_te); print(cfg,"fold",k,"done",flush=True)
    out[cfg]=float(mr(pred).mean()); print(cfg,out[cfg],flush=True)
print(out,"| E3 table: P 0.312, S 0.508")
json.dump(out,open(REV/"revision/lead_recheck/lead_recheck_e3_blood_scgpt.json","w"),indent=1); print("DONE")
