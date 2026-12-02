"""Out-of-fold assembly, endpoints, donor-multinomial intervals and paired contrasts.

Statistics are the pinned skin functions (probe_kernels.skin_statistics().endpoint with the pinned
score / matched / interval). This file only assembles frames, draws the shared donor weights with
the cohort's fixed seed, and writes tables. Usage: score.py <config.json> <output_dir>
"""
import os
import sys
for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_key, "2")
sys.dont_write_bytecode = True
import json
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c
import probe_kernels as k

DRAWS = 5000
SCOPES = {"all": "all_query", "closed": "closed_set"}


def bootstrap(donors, seed):
    k.need(bool(donors) and list(donors) == sorted(set(donors)), "Bootstrap donor order must be sorted/unique")
    return np.random.default_rng(seed).multinomial(len(donors), np.full(len(donors), 1 / len(donors)), size=DRAWS).astype(np.int16)


def collect(cfg):
    a = pd.read_csv(cfg["assignments"], keep_default_na=False)
    k.need(c.sha(cfg["assignments"]) == cfg["assignments_sha256"], "Assignments changed")
    frames, fits = {}, []
    for method in cfg["methods"]:
        for split in ("random", "donor"):
            for level in cfg["levels"]:
                parts = []
                for fold in range(4):
                    folder = Path(cfg["fits"]) / method / f"{split}{fold}" / level
                    record = c.read(folder / "COMPLETE.json")
                    for name in ("predictions.csv",):
                        k.need(c.sha(folder / name) == record["outputs"][name], "Prediction file changed: " + str(folder))
                    b = record["binding"]
                    k.need((b["method"], b["split"], b["fold"], b["level"]) == (method, split, fold, level), "Fit identity differs")
                    part = pd.read_csv(folder / "predictions.csv", keep_default_na=False)
                    query = a[split + "_fold"].to_numpy() == fold
                    k.need(part.cell_id.tolist() == a.loc[query, "cell_id"].tolist(), "Fold prediction IDs differ")
                    classes = set(a.loc[~query, level].astype(str))
                    k.need(set(part.prediction.astype(str)).issubset(classes), "Prediction outside training labels")
                    k.need(part.eligible.tolist() == a.loc[query, level].astype(str).isin(classes).astype(int).tolist(), "Support not training-only")
                    parts.append(part)
                    fits.append(dict(method=method, split=split, fold=fold, level=level, converged=bool(record["converged"]),
                        iterations=int(record["iterations"]), train_cells=int(record["train_cells"]), query_cells=int(record["query_cells"]),
                        training_classes=len(record["training_classes"]),
                        unsupported_query_cells=int((part.eligible == 0).sum()), seconds=float(record["seconds"]),
                        complete_sha256=c.sha(folder / "COMPLETE.json")))
                frame = pd.concat(parts)
                k.need(frame.cell_id.is_unique and set(frame.cell_id) == set(a.cell_id), "OOF coverage differs")
                frame = frame.set_index("cell_id").loc[a.cell_id].reset_index()   # explicit OOF assembly in master order
                k.need(frame.donor_id.tolist() == a.donor_id.tolist(), "OOF donors differ")
                k.need(frame.true_label.astype(str).tolist() == a[level].astype(str).tolist(), "OOF labels differ")
                k.need(frame.fold.tolist() == a[split + "_fold"].tolist(), "OOF folds differ")
                frames[method, level, split] = frame
    return a, frames, pd.DataFrame(fits)


def scenarios(cfg):
    specs = []
    for method in cfg["methods"]:
        for level in cfg["levels"]:
            for split in ("random", "donor"):
                specs.append(dict(kind="endpoint", method=method, level=level, split=split))
                if method != "expression":
                    specs.append(dict(kind="method_minus_expression", method=method, level=level, split=split))
            specs.append(dict(kind="donor_minus_random", method=method, level=level, split="donor"))
    return specs


def strata(cfg, a):
    result = {"all": (np.ones(len(a), dtype=bool), None)}
    for name, spec in cfg.get("strata", {}).items():
        result[name] = (a[spec["column"]].astype(str).eq(str(spec["value"])).to_numpy(), spec.get("levels"))
    return result


def summarize(cfg, a, frames, weights, donors):
    endpoint = k.skin_statistics().endpoint
    records = []
    masks = strata(cfg, a)
    for spec in scenarios(cfg):
        method, level, split = spec["method"], spec["level"], spec["split"]
        left = frames[method, level, split]
        right = None
        if spec["kind"] == "method_minus_expression":
            right = frames["expression", level, split]
        if spec["kind"] == "donor_minus_random":
            right = frames[method, level, "random"]
        for stratum, (mask, only_levels) in masks.items():
            if only_levels is not None and level not in only_levels:
                continue
            values = endpoint(left.loc[mask], None if right is None else right.loc[mask], weights, donors)
            records.append(dict(**spec, stratum=stratum,
                role="secondary" if method == "geneformer_secondary" else "primary", values=values))
    return records


def tables(cfg, records, fits, a, frames, donors, out):
    names = cfg.get("level_names", {})
    flagged = {(r.method, r.level, r.split) for r in fits.itertuples() if not r.converged}
    wide, long = [], []
    for i, r in enumerate(records):
        involved = {(r["method"], r["level"], r["split"])}
        if r["kind"] == "method_minus_expression":
            involved.add(("expression", r["level"], r["split"]))
        if r["kind"] == "donor_minus_random":
            involved.add((r["method"], r["level"], "random"))
        nonconverged = bool(involved & flagged)
        for scope, v in r["values"].items():
            wide.append(dict(cohort=cfg["name"], source_json_index0=i, kind=r["kind"], method=r["method"], level=r["level"],
                split=r["split"], stratum=r["stratum"], role=r["role"], scope=scope, pooled_accuracy=v["pooled_accuracy"],
                equal_donor_macro_recall=v["equal_donor_macro_recall"], query_cells=v["query_cells"], supported_cells=v["supported_cells"],
                supported_fraction=v["supported_fraction"], evaluated_cells=v["evaluated_cells"], interval_estimand=v["interval_estimand"],
                low=v["low"], high=v["high"], informative_donors=v["informative_donors"], valid_resamples=v["valid_resamples"],
                any_nonconverged_fit=nonconverged))
            for endpoint_name, estimate, low, high in (("pooled_accuracy", v["pooled_accuracy"], None, None),
                                                       ("equal_donor_macro_recall", v["equal_donor_macro_recall"], v["low"], v["high"])):
                long.append(dict(cohort=cfg["name"], split=r["split"], label_level=names.get(r["level"], r["level"]), label_column=r["level"],
                    representation=r["method"], role=r["role"], kind=r["kind"], stratum=r["stratum"], scope=SCOPES[scope],
                    endpoint=endpoint_name, estimate=estimate, ci_low=low, ci_high=high,
                    interval="conditional percentile 2.5-97.5, donor multinomial" if low is not None else "none (by protocol)",
                    query_cells=v["query_cells"], evaluated_cells=v["evaluated_cells"], supported_cells=v["supported_cells"],
                    donors=len(donors), informative_donors=v["informative_donors"], valid_resamples=v["valid_resamples"],
                    bootstrap_draws=DRAWS, bootstrap_seed=cfg["bootstrap_seed"], any_nonconverged_fit=nonconverged))
    wide, long = pd.DataFrame(wide), pd.DataFrame(long)
    wide.to_csv(out / "annotation_summary_wide.tsv", sep="\t", index=False, na_rep="NA")
    long.to_csv(out / "annotation_results_long.tsv", sep="\t", index=False, na_rep="NA")
    long[long.kind.ne("endpoint")].to_csv(out / "paired_contrasts_long.tsv", sep="\t", index=False, na_rep="NA")
    fits.to_csv(out / "fit_inventory.tsv", sep="\t", index=False)
    score = k.core().score
    per_donor, per_label = [], []
    for (method, level, split), frame in frames.items():
        universe = sorted(frame.true_label.unique())
        valid = frame.eligible.to_numpy().astype(bool)
        for donor in donors:
            m = frame.donor_id.eq(donor).to_numpy()
            s, _ = score(frame.loc[m, "true_label"], frame.loc[m, "prediction"], valid[m], universe)
            per_donor.append(dict(cohort=cfg["name"], representation=method, label_level=names.get(level, level), split=split, donor_id=donor,
                query_cells=s["query_cells"], supported_cells=s["eligible_cells"], observed_true_labels=int(frame.loc[m, "true_label"].nunique()),
                accuracy_all_query=s["all_accuracy"], macro_recall_all_query=s["all_macro_recall"],
                accuracy_closed_set=s["closed_accuracy"], macro_recall_closed_set=s["closed_macro_recall"]))
        _, rows = score(frame.true_label, frame.prediction, valid, universe)
        for row in rows:
            per_label.append(dict(cohort=cfg["name"], representation=method, label_level=names.get(level, level), split=split, **row))
    pd.DataFrame(per_donor).to_csv(out / "per_donor_scores.tsv", sep="\t", index=False, na_rep="NA")
    pd.DataFrame(per_label).to_csv(out / "per_label_pooled_recall.tsv", sep="\t", index=False, na_rep="NA")
    return wide, long


def main(config, output):
    cfg = c.read(config)
    out = c.owned(output)
    out.mkdir(parents=True, exist_ok=False)
    k.validate_environment()
    a, frames, fits = collect(cfg)
    donors = sorted(a.donor_id.unique())
    weights = bootstrap(donors, cfg["bootstrap_seed"])
    np.savez_compressed(out / "donor_weights.npz", donors=np.array(donors), weights=weights)
    records = summarize(cfg, a, frames, weights, donors)
    (out / "summary.json").write_text(json.dumps(records, indent=2, allow_nan=False) + "\n")
    wide, long = tables(cfg, records, fits, a, frames, donors, out)
    c.write_new(out / "COMPLETE.json", dict(utc=c.now(), status="SCORED", cohort=cfg["name"], cells=len(a), donors=len(donors),
        methods=cfg["methods"], levels=cfg["levels"], fits=len(fits), nonconverged_fits=int((~fits.converged).sum()),
        summary_rows=len(records), bootstrap_seed=cfg["bootstrap_seed"], bootstrap_draws=DRAWS,
        config_sha256=c.sha(config), kernel_pins=k.PINS,
        code_sha256={n: c.sha(c.HERE / n) for n in ("score.py", "probe_kernels.py", "common.py")},
        outputs={p.name: c.sha(p) for p in sorted(out.iterdir())}))
    print((out / "COMPLETE.json").read_text())


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
