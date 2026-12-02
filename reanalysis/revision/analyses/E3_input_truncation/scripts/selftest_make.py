"""Synthetic plumbing test of the E3 code (NO study data). Usage: selftest_make.py <new root under E3/cache/>

Uses E2's synthetic cohort (E2_expression_factorial/cache/selftest_01: random counts, 8 synthetic donors, and the
E2-format fits of that cohort, read-only) and writes random per-cell masks (each stored count kept with probability
0.5 / 0.3 / 0.7) with receipts. The driver is then run with E3_SELFTEST_ROOT set: all-ones gate fits -> gate against
the synthetic E2 fits -> masked fits -> analysis. It proves that the code path runs; nothing about study data.
"""
import json
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import e3common as c

root = c.owned(Path(sys.argv[1]).resolve())
(root / "results/masks").mkdir(parents=True, exist_ok=False)
ref = c.E2 / "cache/selftest_01"
cohorts = json.loads((ref / "COHORTS.json").read_text())
import anndata as ad
x = ad.read_h5ad(cohorts["synth"]["counts"]).X.tocsr()
rng = np.random.default_rng(11)
for model, keep in (("geneformer_v1", 0.7), ("scgpt_cp", 0.3), ("uce", 0.5)):
    m = (x != 0).tocsr()
    m.data = rng.random(len(m.data)) < keep
    m.eliminate_zeros()
    lonely = np.flatnonzero(np.diff(m.indptr) == 0)
    assert len(lonely) == 0
    path = root / "results/masks" / f"mask_{model}_synth.npz"
    sp.save_npz(path, m.astype(np.bool_), compressed=True)
    (root / "results/masks" / f"mask_{model}_synth.COMPLETE.json").write_text(json.dumps(dict(status="PASS", mask_sha256=c.sha(path), synthetic=True)))
(root / "PROTOCOL.md").write_text("synthetic plumbing test placeholder\n")
(root / "PROTOCOL.sha256.json").write_text(json.dumps(dict(sha256=c.sha(root / "PROTOCOL.md"))))
print("E3 self-test root ready:", root)
