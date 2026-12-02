"""Engineering decision E2 (PROTOCOL.md section 5): BLAS/float64 replacement of the scib-metrics silhouette distance kernel.
Only the pairwise-distance kernel is replaced; the scib-metrics reduction code (_silhouette_reduce) is unchanged."""
import numpy as np
import jax.numpy as jnp

_cache = dict(ref=None, y64=None, yy=None)


def fast_cdist(x, y, metric="euclidean"):
    if metric not in ("euclidean", "cosine"):
        raise ValueError("Invalid metric choice, must be one of ['euclidean' or 'cosine'].")
    if _cache["ref"] is not y:  # holding the reference keeps the object alive, so identity cannot be recycled
        y64 = np.asarray(y, dtype=np.float64)
        _cache.update(ref=y, y64=y64, yy=np.einsum("ij,ij->i", y64, y64))
    y64, yy = _cache["y64"], _cache["yy"]
    x64 = np.asarray(x, dtype=np.float64)
    xx = np.einsum("ij,ij->i", x64, x64)
    g = x64 @ y64.T
    if metric == "euclidean":
        g *= -2.0; g += xx[:, None]; g += yy[None, :]
        np.maximum(g, 0.0, out=g); np.sqrt(g, out=g)
    else:
        g /= np.sqrt(xx[:, None] * yy[None, :])
        np.subtract(1.0, g, out=g); np.clip(g, 0.0, 2.0, out=g)
    return jnp.asarray(g.astype(np.float32))


def install():
    import scib_metrics.utils._silhouette as s
    if getattr(s, "_c1_original_cdist", None) is None:
        s._c1_original_cdist = s.cdist
    s.cdist = fast_cdist


def uninstall():
    import scib_metrics.utils._silhouette as s
    if getattr(s, "_c1_original_cdist", None) is not None:
        s.cdist = s._c1_original_cdist
    _cache.update(ref=None, y64=None, yy=None)
