"""Metadata-only cohort selection, labels and folds (protocol sections 3-5). No counts, no model."""
import hashlib
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from anndata._io.specs import read_elem

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as c

OUT = c.owned(c.D / "data/lung")
TAB = c.owned(c.D / "results/selection")
SEEDS = dict(cell="hlca-lung-cell-42", donor_select="hlca-lung-donor-select-42",
             donor_fold="hlca-lung-donor-fold-42", random_fold="hlca-lung-random-fold-42")
KEEP = ["donor_id", "sample", "assay", "sex", "development_stage", "smoking_status", "tissue", "disease",
        "ann_level_1", "ann_level_2", "ann_level_3", "ann_level_4", "ann_level_5", "ann_finest_level"]


def rank(seed, key, separator):
    return hashlib.sha256((seed + separator + str(key)).encode()).hexdigest()


def main():
    protocol = c.read(c.D / "PROTOCOL.sha256.json")
    assert c.sha(c.D / "PROTOCOL.md") == protocol["sha256"], "Protocol changed after hashing"
    evidence = c.read(c.D / "results/count_evidence/COUNT_EVIDENCE.json")
    assert evidence["gate"]["status"] == "PASS_RAW_INTEGER_COUNTS", "Raw-count gate not passed"
    OUT.mkdir(parents=True, exist_ok=False)
    TAB.mkdir(parents=True, exist_ok=False)
    with h5py.File(c.SOURCE_H5AD, "r") as f:
        obs = read_elem(f["obs"])
    assert obs.index.is_unique
    obs.index = obs.index.astype(str)
    study = obs["study"].astype(str).eq(c.STUDY).to_numpy()
    elig = c.eligible_mask(obs)
    s = obs.loc[study].copy()
    s["eligible"] = elig[study]
    s["adult"] = s["development_stage"].map(c.is_adult).astype(bool)
    donor_table = s.groupby(s["donor_id"].astype(str)).agg(
        study_cells=("eligible", "size"), eligible_cells=("eligible", "sum"), adult=("adult", "all"),
        development_stage=("development_stage", lambda v: "|".join(sorted(set(map(str, v))))),
        samples=("sample", lambda v: v.astype(str).nunique()),
        assay=("assay", lambda v: "|".join(sorted(set(map(str, v))))),
        sex=("sex", lambda v: "|".join(sorted(set(map(str, v))))),
        smoking_status=("smoking_status", lambda v: "|".join(sorted(set(map(str, v)))))).sort_index()
    level = None
    for per_donor in (1000, 800, 600):
        qualifying = sorted(donor_table.index[donor_table.eligible_cells >= per_donor])
        if len(qualifying) >= 16:
            level = per_donor
            break
    assert level is not None, "STOP: fewer than 16 donors even at 600 cells per donor"
    if len(qualifying) > 32:
        qualifying = sorted(sorted(qualifying, key=lambda d: (rank(SEEDS["donor_select"], d, "|"), d))[:32])
    donors = sorted(qualifying)
    donor_table["qualifies_at_level"] = donor_table.index.isin(donors)
    donor_table["cells_per_donor_level"] = level
    e = obs.loc[elig]
    donor_of = e["donor_id"].astype(str)
    selected = {}
    for d in donors:
        ids = list(e.index[(donor_of == d).to_numpy()])
        assert len(ids) >= level
        selected[d] = sorted(ids, key=lambda x: (rank(SEEDS["cell"], x, ":"), x))[:level]
    ids = [selected[d][i] for i in range(level) for d in donors]
    assert len(ids) == len(set(ids)) == level * len(donors)
    table = obs.loc[ids, KEEP].astype(str).copy()
    table.insert(0, "source_row", obs.index.get_indexer(ids))
    table.insert(0, "master_row", np.arange(len(ids)))
    native3 = ~table["ann_level_3"].isin(c.NULL_LABELS)
    assert not table.loc[~native3, "ann_level_2"].isin(c.NULL_LABELS).any(), "STOP: no level-2 label to carry forward"
    table["coarse_label"] = np.where(native3, table["ann_level_3"], "L2:" + table["ann_level_2"])
    table["fine_label"] = table["ann_finest_level"]
    table["coarse_native_level3"] = native3.astype(int)
    assert not table["fine_label"].isin(c.NULL_LABELS).any() and not table["coarse_label"].isin(c.NULL_LABELS).any()
    order = sorted(donors, key=lambda d: (rank(SEEDS["donor_fold"], d, "|"), d))
    donor_fold = {d: i % 4 for i, d in enumerate(order)}
    table["donor_fold"] = [donor_fold[d] for d in table.donor_id]
    random_fold = {}
    for d in donors:
        ordered = sorted(selected[d], key=lambda x: (rank(SEEDS["random_fold"], x, "|"), x))
        random_fold.update({cell: i % 4 for i, cell in enumerate(ordered)})
    table["random_fold"] = [random_fold[x] for x in ids]
    donor_table["donor_fold"] = pd.Series(donor_fold)
    donor_table["donor_fold_hash_rank"] = pd.Series({d: i for i, d in enumerate(order)})
    assert table.index.is_unique and (table.source_row >= 0).all()
    assert table.groupby("donor_id").donor_fold.nunique().eq(1).all()
    assert table.groupby(["donor_id", "random_fold"]).size().eq(level // 4).all()
    table.to_csv(OUT / "assignments.csv", index_label="cell_id")
    (OUT / "cell_ids.json").write_text(json.dumps(ids, indent=0) + "\n")
    (OUT / "cell_ids.txt").write_text("\n".join(ids) + "\n")
    donor_table.to_csv(TAB / "donor_table.tsv", sep="\t", index_label="donor_id")
    for name, col in (("coarse", "coarse_label"), ("fine", "fine_label")):
        counts = table.groupby(col).agg(cells=("master_row", "size"), donors=("donor_id", "nunique")).sort_values(["cells"], ascending=False)
        for split in ("donor", "random"):
            per = pd.crosstab(table[col], table[split + "_fold"])
            for k in range(4):
                counts[f"{split}_fold{k}_cells"] = per[k].reindex(counts.index).fillna(0).astype(int)
        counts.to_csv(TAB / f"label_counts_{name}.tsv", sep="\t", index_label="label")
        pd.crosstab(table[col], table["donor_id"]).to_csv(TAB / f"label_by_donor_{name}.tsv", sep="\t", index_label="label")
    fold_table = table.groupby("donor_fold").agg(donors=("donor_id", "nunique"), cells=("master_row", "size"),
        coarse_labels=("coarse_label", "nunique"), fine_labels=("fine_label", "nunique"))
    fold_table.to_csv(TAB / "donor_fold_summary.tsv", sep="\t", index_label="donor_fold")
    record = dict(utc=c.now(), protocol_sha256=protocol["sha256"], source_sha256=c.SOURCE_SHA256, study=c.STUDY,
        seeds=SEEDS, study_cells=int(study.sum()), study_donors=int(s["donor_id"].astype(str).nunique()),
        eligible_cells=int(s.eligible.sum()), eligible_donors=int(s.loc[s.eligible, "donor_id"].astype(str).nunique()),
        cells_per_donor_level_used=level, qualifying_donors=len(donors), selected_cells=len(ids),
        donor_fold_sizes=[int((pd.Series(donor_fold) == k).sum()) for k in range(4)],
        random_fold_sizes=[int((table.random_fold == k).sum()) for k in range(4)],
        coarse_labels=int(table.coarse_label.nunique()), fine_labels=int(table.fine_label.nunique()),
        coarse_carry_forward_cells=int((~native3).sum()),
        coarse_carry_forward_labels=sorted(table.loc[~native3, "coarse_label"].unique()),
        ordered_cell_ids_sha256=c.ordered_digest(ids), donors=donors,
        files={str(p.relative_to(c.D)): c.sha(p) for folder in (OUT, TAB) for p in sorted(folder.iterdir())},
        code_sha256=c.sha(__file__), counts_read=False, model_forwards=0, fits=0,
        phase="METADATA_FROZEN_BEFORE_COUNT_EXTRACTION")
    c.write_new(c.D / "data/lung/SELECTION.json", record)
    print(json.dumps({k: v for k, v in record.items() if k not in ("donors", "files")}, indent=1))
    print(donor_table.to_string())


if __name__ == "__main__":
    main()
