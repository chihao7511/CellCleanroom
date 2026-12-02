"""E1 post-hoc integrity check of the finished units (read-only on markers and assignments; no fitting, no scoring).

For every cohort that passed the gate:
  1. every expected unit exists exactly once and its array hash equals the marker;
  2. the ordered training-cell digest of a unit is identical for all five representations (paired training sets);
  3. the digest equals the digest recomputed from the assignments and the protocol's hash-rank rule;
  4. training donors / cells equal the protocol sizes; subsets are nested along each axis within an order;
  5. the query set of every unit is the complete held-out fold; no training donor is a test donor.
Writes results/verify/VERIFY_<utc>.json. Usage: e1_verify.py
"""
import os
import sys
os.sched_setaffinity(0, {160})
sys.dont_write_bytecode = True
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e1_common as c


def main():
    report = {}
    for cohort in c.COHORT_ORDER:
        gate = c.gate_dir(cohort) / "GATE.json"
        if not gate.exists() or c.read(gate)["status"] != "PASS":
            continue
        a = c.load_assignments(cohort)
        per = c.COHORTS[cohort]["cells_per_donor"]
        cache, checks = {}, dict(units=0, array_hash_ok=0, paired_digest_ok=0, recomputed_digest_ok=0, size_ok=0, nested_ok=0,
                                 nested_checked=0, query_ok=0, no_donor_leak=0)
        for fold in c.FOLDS:
            query = a.donor_fold.to_numpy() == fold
            qd = c.ordered_digest(a.loc[query, "cell_id"])
            n_train_donors = int(a.loc[~query, "donor_id"].nunique())
            masks = {}
            for u in c.units(cohort, "expression"):
                train, _ = c.train_mask(cohort, a, fold, u, cache)
                masks[u["id"]] = train
                digest = c.ordered_digest(a.loc[train, "cell_id"])
                markers = []
                for rep in c.REPS:
                    npz, marker = c.unit_paths(cohort, rep, fold, u["id"])
                    m = c.read(marker)
                    markers.append(m)
                    checks["units"] += 1
                    checks["array_hash_ok"] += int(c.sha(npz) == m["npz_sha256"])
                    checks["query_ok"] += int(m["query_ids_sha256"] == qd and m["query_cells"] == int(query.sum()))
                    checks["recomputed_digest_ok"] += int(m["training_ids_sha256"] == digest)
                    if u["axis"] == "donors":
                        donors = c.n_donors(u["fraction"], n_train_donors)
                        ok = m["train_donors"] == donors and m["train_cells"] == donors * per
                    elif u["axis"] == "cells":
                        ok = m["train_donors"] == n_train_donors and m["train_cells"] == n_train_donors * u["size"]
                    else:
                        ok = m["train_donors"] == n_train_donors and m["train_cells"] == n_train_donors * per
                    checks["size_ok"] += int(ok)
                    checks["no_donor_leak"] += int(set(a.loc[train, "donor_id"]).isdisjoint(a.loc[query, "donor_id"]))
                checks["paired_digest_ok"] += int(len({m["training_ids_sha256"] for m in markers}) == 1) * len(markers)
            full = masks["lr__full__gate"]
            for order in range(c.N_ORDERS):
                chain = [masks[f"lr__donors-{n}of{d}__o{order:02d}"] for n, d in c.DONOR_FRACTIONS] + [full]
                chain2 = [masks[f"lr__cells-{s:04d}__o{order:02d}"] for s in c.CELL_SIZES[cohort]] + [full]
                for seq in (chain, chain2):
                    for small, large in zip(seq[:-1], seq[1:]):
                        checks["nested_checked"] += 1
                        checks["nested_ok"] += int(not (small & ~large).any() and small.sum() < large.sum())
        expected = sum(len(c.units(cohort, rep)) for rep in c.REPS) * len(c.FOLDS)
        on_disk = len(list((c.FITS / cohort).glob("*/fold*/*.json")))
        checks.update(units_expected=expected, marker_files_on_disk=on_disk,
                      all_ok=bool(checks["units"] == expected == on_disk and all(checks[k] == expected for k in
                                  ("array_hash_ok", "paired_digest_ok", "recomputed_digest_ok", "size_ok", "query_ok", "no_donor_leak"))
                                  and checks["nested_ok"] == checks["nested_checked"]))
        report[cohort] = checks
        print(cohort, checks, flush=True)
    out = c.owned(c.E1 / "results/verify")
    out.mkdir(exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    c.write_new(out / f"VERIFY_{stamp}.json", dict(utc=c.now(), cohorts=report, code_sha256=c.sha(Path(__file__))))


if __name__ == "__main__":
    main()
