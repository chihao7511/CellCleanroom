"""Timing-only feasibility probe on SYNTHETIC random data (no study data, no metric on real cells)."""
import os, time
for k in ["OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMBA_NUM_THREADS"]: os.environ[k]="1"
os.environ["XLA_FLAGS"]="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
os.environ["JAX_PLATFORMS"]="cpu"
os.sched_setaffinity(0, {150})
import numpy as np, jax, jax.numpy as jnp
from scib_metrics.utils import cdist, silhouette_samples
from scib_metrics.utils._kmeans import _get_dist_labels
rng=np.random.default_rng(0)
for n,d in [(64000,1280),(64000,50)]:
    X=rng.standard_normal((n,d)).astype(np.float32); lab=rng.integers(0,29,n)
    t=time.time(); r=np.asarray(cdist(X[:256],X)); t1=time.time()-t
    t=time.time(); r=np.asarray(cdist(X[256:512],X)); t2=time.time()-t
    print(n,d,"cdist chunk first(with jit)",round(t1,2),"second",round(t2,2),"-> full silhouette est min",round(t2*n/256/60,1),flush=True)
    t=time.time(); s=silhouette_samples(X[:4096],lab[:4096]); print("sil 4096",round(time.time()-t,2),flush=True)
    C=X[:29].copy()
    t=time.time(); dist,l=_get_dist_labels(X,C); l=np.asarray(l); print("kmeans dist step (K=29)",round(time.time()-t,2),flush=True)
    t=time.time(); dist,l=_get_dist_labels(X,C); l=np.asarray(l); print("kmeans dist step 2",round(time.time()-t,2),flush=True)
    from sklearn.neighbors import NearestNeighbors
    t=time.time(); nn=NearestNeighbors(n_neighbors=90,algorithm="brute",metric="euclidean").fit(X); dd,ii=nn.kneighbors(X[:4000]); t3=time.time()-t
    print("sklearn brute knn 4000 queries",round(t3,2),"-> full est min",round(t3*n/4000/60,1),flush=True)
