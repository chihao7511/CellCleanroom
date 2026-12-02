"""Hashes of every E2 file that E3 reads or must reproduce (hashing only; run before the protocol is frozen).
Writes results/E2_REFERENCE.json once."""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import e3common as c


def main():
    ref = {}
    for rel in ("PROTOCOL.md", "RECEIPT.json", "results/tables/cells_long.tsv", "results/tables/thread_sensitivity.tsv",
                "results/tables/encoder_reference.tsv", "scripts/run_unit.py", "scripts/e2common.py", "scripts/e2stats.py",
                "scripts/cov_geneformer.py", "scripts/cov_scgpt.py", "scripts/cov_uce.py"):
        ref[rel] = c.sha(c.E2 / rel)
    for cohort, cfg in c.COHORTS.items():
        ref[f"results/coverage/masks_{cohort}.npz"] = c.sha(c.E2 / f"results/coverage/masks_{cohort}.npz")
        for model in c.MODELS:
            rel = f"results/coverage/retention_{model}_{cohort}.tsv.gz"
            ref[rel] = c.sha(c.E2 / rel)
        for spec, rep in (("log1p_cp10k-R1000", "G_t1diag"), ("log1p_cp10k-R1000", "G"), ("log1p_cp10k-R5000", "Ps")):
            for fold in range(4):
                for level in cfg["levels"]:
                    rel = f"results/fits/{cohort}/grid/{spec}/fold{fold}/{rep}/{level}/predictions.csv.gz"
                    ref[rel] = c.sha(c.E2 / rel)
    c.write_new(c.RESULTS / "E2_REFERENCE.json", dict(utc=c.now(), e2_root=str(c.E2), files=len(ref), sha256=ref))
    print("E2 reference files hashed:", len(ref))


if __name__ == "__main__":
    main()
