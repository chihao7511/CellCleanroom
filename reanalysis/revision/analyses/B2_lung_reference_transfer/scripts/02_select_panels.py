#!/usr/bin/env python
"""B2 step 2 — panel selection from obs metadata only (no expression, no model output).
Recipe follows reference_extension_v1/reference_design.py + prepare_panels.py (blood two-reference analysis):
seeded SHA-256 donor ranking, SHA-256 cell ranking within donor, NATIVE = hash prefix, LABEL-MATCHED = identical label
totals from normalized componentwise minima of mean within-donor proportions, largest-remainder allocation, integer
transport with fixed donor row sums and available-cell capacities, cells taken in the fixed hash order.
Adaptations (stated in PROTOCOL.md): six donors; common TOTAL budget with donor-balanced round-robin quotas because the
common per-donor budget rule gives 200 (< 300); matched target computed from the five primary references and applied to
all seven. Usage: python -I 02_select_panels.py"""
import os, sys, json, warnings
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy import sparse
from scipy.optimize import milp, Bounds, LinearConstraint
from b2_common import *


def allocate(probabilities, total):                      # identical to reference_design.allocate
    raw = np.asarray(probabilities) * total
    result = np.floor(raw).astype(int)
    for i in sorted(range(len(raw)), key=lambda i: (-(raw[i] - result[i]), i))[:total - result.sum()]:
        result[i] += 1
    return result


def bounded_transport(capacity, row_sums, target):       # prepare_panels.bounded_transport with a vector of donor row sums
    nd, nl = capacity.shape
    matrix = sparse.vstack([sparse.kron(sparse.eye(nd), np.ones((1, nl))), sparse.kron(np.ones((1, nd)), sparse.eye(nl))], format="csc")
    rhs = np.r_[np.asarray(row_sums), target]
    cost = np.array([int(rank("quota-v1", i)[:8], 16) % 1000000 for i in range(nd * nl)])
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Unrecognized options detected.*")
        fit = milp(cost, integrality=np.ones(nd * nl), bounds=Bounds(0, capacity.ravel()), constraints=LinearConstraint(matrix, rhs, rhs),
                   options={"time_limit": 60, "mip_rel_gap": 0.0})
    if not fit.success:
        raise ValueError("NOT_ESTIMABLE exact transport: " + str(fit.message))
    q = np.rint(fit.x).astype(int).reshape(nd, nl)
    if (not np.allclose(fit.x, q.ravel(), atol=1e-6, rtol=0) or (q < 0).any() or (q > capacity).any()
            or not np.array_equal(q.sum(1), np.asarray(row_sums)) or not np.array_equal(q.sum(0), target)):
        raise ValueError("Invalid integer quotas")
    return q


def relaxed_transport(capacity, row_sums, target):
    """Minimal relaxation of the blood transport, used only where the exact transport is infeasible: label totals stay exact,
    donor totals may deviate from their quotas, and the total absolute deviation is minimized first (stage 1); among those
    solutions the same hashed cost as the exact transport is minimized (stage 2)."""
    nd, nl = capacity.shape
    nx = nd * nl
    rows = sparse.hstack([sparse.kron(sparse.eye(nd), np.ones((1, nl))), -sparse.eye(nd), sparse.eye(nd)])
    cols = sparse.hstack([sparse.kron(np.ones((1, nd)), sparse.eye(nl)), sparse.csr_matrix((nl, 2 * nd))])
    A = sparse.vstack([rows, cols], format="csc"); rhs = np.r_[np.asarray(row_sums), target]
    bounds = Bounds(np.zeros(nx + 2 * nd), np.r_[capacity.ravel(), np.full(2 * nd, float(sum(row_sums)))])
    integrality = np.ones(nx + 2 * nd)
    dev = np.r_[np.zeros(nx), np.ones(2 * nd)]
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Unrecognized options detected.*")
        f1 = milp(dev, integrality=integrality, bounds=bounds, constraints=LinearConstraint(A, rhs, rhs), options={"time_limit": 60, "mip_rel_gap": 0.0})
        if not f1.success:
            raise ValueError("NOT_ESTIMABLE even with relaxed donor totals: " + str(f1.message))
        d_star = int(round(f1.fun))
        cost = np.r_[np.array([int(rank("quota-v1", i)[:8], 16) % 1000000 for i in range(nx)]), np.zeros(2 * nd)]
        f2 = milp(cost, integrality=integrality, bounds=bounds, constraints=[LinearConstraint(A, rhs, rhs), LinearConstraint(dev.reshape(1, -1), d_star, d_star)],
                  options={"time_limit": 60, "mip_rel_gap": 0.0})
    if not f2.success:
        raise ValueError("NOT_ESTIMABLE relaxed transport stage 2: " + str(f2.message))
    q = np.rint(f2.x[:nx]).astype(int).reshape(nd, nl)
    if (not np.allclose(f2.x[:nx], q.ravel(), atol=1e-6, rtol=0) or (q < 0).any() or (q > capacity).any() or not np.array_equal(q.sum(0), target)
            or int(np.abs(q.sum(1) - np.asarray(row_sums)).sum()) != d_star):
        raise ValueError("Invalid relaxed integer quotas")
    return q, d_star


def round_robin(avail, order, total):
    """Donor-balanced quotas: one cell at a time in hash order of donors, skipping exhausted donors (= water-filling)."""
    q = {d: 0 for d in order}
    if sum(avail[d] for d in order) < total:
        raise ValueError("NOT_ESTIMABLE: fewer eligible cells than the common total budget")
    n = 0
    while n < total:
        for d in order:
            if n < total and q[d] < avail[d]:
                q[d] += 1; n += 1
    return q


dest = B2 / "results/panels"; dest.mkdir(parents=True, exist_ok=False)
e = eligible_obs()
e["label_origin"] = e.study.map(LABEL_ORIGIN)
assert set(e.study) == set(STUDIES)
# ---- population ledger -------------------------------------------------------------------------------------------
led = []
for s in STUDIES:
    x = e[e.study == s]
    led.append(dict(study=s, role="query" if s == QUERY else ("primary_reference" if s in PRIMARY else "sensitivity_b_small_reference"), label_origin=LABEL_ORIGIN[s],
                    eligible_cells=len(x), eligible_donors=x.donor.nunique(), cells_in_L8=int(x.label.isin(L8).sum()), cells_in_L11=int(x.label.isin(L11).sum()),
                    cells_label_Unknown_or_missing=int(x.label.isin(["Unknown", "None", "<missing>"]).sum()),
                    assay="; ".join("%s=%d" % kv for kv in x.assay.value_counts().items()), lung_condition="; ".join(sorted(set(x.lung_condition.astype(str))))))
pd.DataFrame(led).to_csv(B2 / "results/population_ledger.tsv", sep="\t", index=False)
# ---- common per-donor budget rule (computed on the primary label set, primary references) ------------------------
p8 = e[e.label.isin(L8)]
donor_counts = p8.groupby(["study", "donor"]).size().rename("cells_L8").reset_index()
c11 = e[e.label.isin(L11)].groupby(["study", "donor"]).size().rename("cells_L11").reset_index()
donor_counts = donor_counts.merge(c11, on=["study", "donor"], how="outer").fillna(0)
sixth = {s: int(sorted(donor_counts[donor_counts.study == s].cells_L8, reverse=True)[DONORS_PER_REFERENCE - 1]) for s in PRIMARY}
per_donor_budget_rule = (min(sixth.values()) // 100) * 100
budget_mode = "common_per_donor_budget" if per_donor_budget_rule >= 300 else "common_total_budget_donor_balanced"
assert budget_mode == "common_total_budget_donor_balanced" and per_donor_budget_rule == 200, (sixth, per_donor_budget_rule)
# ---- donors ------------------------------------------------------------------------------------------------------
donors, rows = {}, []
for s in REFERENCES:
    dc = donor_counts[donor_counts.study == s].set_index("donor")
    salt = DONOR_SALT + ":" + s
    if s in SMALL:
        chosen, rule = sorted(dc.index, key=lambda d: (rank(salt, d), d)), "all three donors (sub-threshold study)"
    elif len(dc) == DONORS_PER_REFERENCE:
        chosen, rule = sorted(dc.index, key=lambda d: (rank(salt, d), d)), "exactly six eligible donors: all used"
    else:
        cand = [d for d in dc.index if dc.loc[d, "cells_L8"] >= MIN_DONOR_CELLS_FOR_RANKING]
        chosen, rule = sorted(cand, key=lambda d: (rank(salt, d), d))[:DONORS_PER_REFERENCE], "first six by SHA-256 rank among donors with >=300 L8-eligible cells"
        if len(chosen) != DONORS_PER_REFERENCE: raise ValueError("fewer than six rankable donors: " + s)
    donors[s] = chosen
    for d in dc.index:
        rows.append(dict(study=s, donor_id=d, cells_L8=int(dc.loc[d, "cells_L8"]), cells_L11=int(dc.loc[d, "cells_L11"]), sha256_rank=rank(salt, d),
                         selected=d in chosen, hash_order=chosen.index(d) + 1 if d in chosen else "", rule=rule,
                         assay="; ".join(sorted(set(e[(e.study == s) & (e.donor == d)].assay)))))
pd.DataFrame(rows).sort_values(["study", "sha256_rank"]).to_csv(B2 / "results/donor_selection.tsv", sep="\t", index=False)
# ---- panels ------------------------------------------------------------------------------------------------------
panels, composition, quota_rows = [], {}, []
keep_cols = ["row", "study", "donor", "sample", "assay", "label", "label_origin"]
def save(study, ls, comp, ids, labels):
    frame = e.loc[ids, keep_cols].copy()
    assert frame.index.is_unique and len(frame) == TOTAL_BUDGET
    fn = "%s_%s_%s.csv.gz" % (ls, comp, study)
    frame.to_csv(dest / fn, index_label="cell_id", compression={"method": "gzip", "mtime": 0})
    counts = frame.label.value_counts().reindex(labels, fill_value=0)
    panels.append(dict(reference=study, label_set=ls, composition=comp, cells=len(frame), donors=int(frame.donor.nunique()), manifest=fn, sha256=sha(dest / fn),
                       label_counts={k: int(v) for k, v in counts.items()}, label_donor_support={k: int(frame[frame.label == k].donor.nunique()) for k in labels},
                       cells_per_donor={d: int(n) for d, n in frame.donor.value_counts().items()}, assay_counts={k: int(v) for k, v in frame.assay.value_counts().items()},
                       all_labels_present=bool((counts > 0).all()), label_origin=LABEL_ORIGIN[study], flag_small_3_donor=study in SMALL))
    return panels[-1]
for ls, labels in LABELSETS.items():
    sub = e[e.label.isin(labels)]
    quotas, ranked, caps, props = {}, {}, {}, {}
    for s in REFERENCES:
        x = sub[sub.study == s]
        salt = CELL_SALT + ":" + s + ":" + ls
        avail = x.groupby("donor").size().to_dict()
        quotas[s] = round_robin({d: avail.get(d, 0) for d in donors[s]}, donors[s], TOTAL_BUDGET)
        groups = x.groupby("donor").groups
        ids = []
        for d in donors[s]:
            ids.extend(sorted(map(str, groups[d]), key=lambda c: (rank(salt, c), c))[:quotas[s][d]])
        save(s, ls, "native", ids, labels)
        tab = pd.crosstab(x.donor, x.label).reindex(index=donors[s], columns=labels, fill_value=0)
        caps[s] = tab.to_numpy(dtype=int)
        props[s] = tab.div(tab.sum(axis=1), axis=0).mean(axis=0).to_numpy()
        g2 = x.groupby(["donor", "label"]).groups
        ranked[s] = {(d, l): sorted(map(str, g2.get((d, l), [])), key=lambda c: (rank(salt, c), c)) for d in donors[s] for l in labels}
        for d in donors[s]:
            quota_rows.append(dict(label_set=ls, study=s, donor_id=d, eligible_cells_in_label_set=int(avail.get(d, 0)), quota=quotas[s][d], capped_by_availability=bool(quotas[s][d] == avail.get(d, 0))))
    p = np.minimum.reduce([props[s] for s in PRIMARY])
    if (p <= 0).any(): raise ValueError("Zero selected-donor support for a label in a primary reference")
    p = p / p.sum()
    target = allocate(p, TOTAL_BUDGET)
    composition[ls] = dict(labels=labels, defined_from=PRIMARY, mean_within_donor_proportions={s: props[s].tolist() for s in REFERENCES},
                           normalized_componentwise_minimum=p.tolist(), target_label_totals=target.tolist(), matched_status={})
    composition[ls]["matched_rule_by_reference"] = {}
    for s in REFERENCES:
        rs = [quotas[s][d] for d in donors[s]]
        try:
            q = bounded_transport(caps[s], rs, np.array(target)); strict, dev_total = True, 0
        except ValueError as err:
            strict_message = str(err)
            q, dev_total = relaxed_transport(caps[s], rs, np.array(target)); strict = False
        if strict:                                        # the relaxed program must reproduce the exact solution when deviation 0 is attainable
            q2, d2 = relaxed_transport(caps[s], rs, np.array(target)); assert d2 == 0 and np.array_equal(q, q2)
        ids = [c for i, d in enumerate(donors[s]) for j, l in enumerate(labels) for c in ranked[s][d, l][:q[i, j]]]
        save(s, ls, "matched", ids, labels)
        composition[ls]["matched_status"][s] = "FEASIBLE_EXACT_LABEL_MATCH" if strict else "EXACT_TRANSPORT_INFEASIBLE__MINIMAL_RELAXATION_OF_DONOR_TOTALS"
        composition[ls]["matched_rule_by_reference"][s] = dict(strict_blood_transport_feasible=strict, strict_message="" if strict else strict_message,
            total_absolute_deviation_of_donor_totals=int(dev_total), donor_quota=dict(zip(donors[s], rs)), donor_total_in_matched_panel=dict(zip(donors[s], map(int, q.sum(1)))),
            donor_by_label_quota={d: dict(zip(labels, map(int, q[i]))) for i, d in enumerate(donors[s])}, donor_by_label_capacity={d: dict(zip(labels, map(int, caps[s][i]))) for i, d in enumerate(donors[s])})
    q = sub[sub.study == QUERY][keep_cols].copy()
    qfn = "%s_query_%s.csv.gz" % (ls, QUERY)
    q.sort_values("row").to_csv(dest / qfn, index_label="cell_id", compression={"method": "gzip", "mtime": 0})
    allq = e[e.study == QUERY]
    composition[ls]["query"] = dict(manifest=qfn, sha256=sha(dest / qfn), scored_cells=len(q), scored_donors=int(q.donor.nunique()), eligible_query_cells_all_labels=len(allq),
        eligible_query_donors=int(allq.donor.nunique()), fraction_of_eligible_query_cells_scored=len(q) / len(allq),
        label_counts={k: int(v) for k, v in q.label.value_counts().reindex(labels, fill_value=0).items()},
        label_donor_support={k: int(q[q.label == k].donor.nunique()) for k in labels}, cells_per_donor_min_median_max=[int(q.donor.value_counts().min()), float(q.donor.value_counts().median()), int(q.donor.value_counts().max())])
for pnl in panels:
    if pnl["composition"] == "matched":
        pnl["strict_blood_transport_feasible"] = composition[pnl["label_set"]]["matched_rule_by_reference"][pnl["reference"]]["strict_blood_transport_feasible"]
pd.DataFrame(quota_rows).to_csv(B2 / "results/donor_quotas.tsv", sep="\t", index=False)
write_json(dest / "PANELS.json", dict(script_sha256=sha(os.path.abspath(__file__)), common_sha256=sha(os.path.join(os.path.dirname(os.path.abspath(__file__)), "b2_common.py")),
    obs_table=str(OBS), obs_table_sha256=sha(OBS), model_outputs_used=False, expression_used=False,
    budget_rule=dict(sixth_largest_donor_L8_cells_per_primary_reference=sixth, common_per_donor_budget_by_rule=per_donor_budget_rule, mode=budget_mode,
                     total_cells_per_reference=TOTAL_BUDGET, nominal_per_donor=NOMINAL_PER_DONOR),
    donors=donors, composition=composition, panels=panels))
print(json.dumps(dict(budget_rule=sixth, per_donor_budget_by_rule=per_donor_budget_rule, matched={ls: composition[ls]["matched_status"] for ls in LABELSETS},
                      targets={ls: dict(zip(composition[ls]["labels"], composition[ls]["target_label_totals"])) for ls in LABELSETS},
                      query={ls: {k: composition[ls]["query"][k] for k in ("scored_cells", "scored_donors", "fraction_of_eligible_query_cells_scored")} for ls in LABELSETS}), indent=1))
for pnl in panels:
    print(pnl["label_set"], pnl["composition"], pnl["reference"], "all_labels_present=%s" % pnl["all_labels_present"], pnl["label_counts"], "| donors/label min", min(pnl["label_donor_support"].values()), "| per donor", sorted(pnl["cells_per_donor"].values()))
