"""Shared constants and helpers for Workstream B2 (lung multi-reference transfer). No model code here."""
import hashlib, json, os
from pathlib import Path

R = Path("/path/to/cellcleanroom_work/work/revision")
B2 = R / "B2_lung_reference_transfer"
SCREEN = R / "B_reference_screen"
H5AD = SCREEN / "data/h5ad/lung_hlca_full__9f222629-9e39-47d0-b83f-e08d610c7479/5f863718-02a6-46cb-83e7-52be988b915b.h5ad"
H5AD_SHA256 = "ab7348fb57e9cf15077c60d9a62b990b92edf9a7028fead2675b3bb21c864308"
OBS = SCREEN / "data/obs/lung_hlca_full.obs.prepared.parquet"

QUERY = "Banovich_Kropski_2020"
PRIMARY = ["Misharin_Budinger_2018", "Lafyatis_Rojas_2019", "Teichmann_Meyer_2019", "Meyer_2021", "Schiller_2021"]
SMALL = ["Krasnow_2020", "Meyer_2019"]                      # 3-donor, sub-threshold, sensitivity (b) only
REFERENCES = PRIMARY + SMALL
STUDIES = [QUERY] + REFERENCES
LABEL_ORIGIN = {"Misharin_Budinger_2018": "manual", "Lafyatis_Rojas_2019": "manual", "Teichmann_Meyer_2019": "manual",
                "Meyer_2021": "transferred", "Schiller_2021": "transferred", "Krasnow_2020": "manual", "Meyer_2019": "manual",
                "Banovich_Kropski_2020": "manual"}
COLLECTIONS = {"primary_R-mixed-5": PRIMARY,
               "sensitivity_a_manual-3": ["Misharin_Budinger_2018", "Lafyatis_Rojas_2019", "Teichmann_Meyer_2019"],
               "sensitivity_b_manual-5": ["Misharin_Budinger_2018", "Lafyatis_Rojas_2019", "Teichmann_Meyer_2019", "Krasnow_2020", "Meyer_2019"]}
L8 = sorted(["AT2", "Dendritic cells", "EC venous", "Fibroblasts", "Macrophages", "Monocytes", "Secretory", "T cell lineage"])
L11 = sorted(L8 + ["EC capillary", "Mast cells", "Multiciliated lineage"])
LABELSETS = {"L8": L8, "L11": L11}
LABEL_COL = "ann_level_3"
DONOR_SALT = "b2-lung-reference-donor-v1-42"
CELL_SALT = "b2-lung-reference-cell-v1-42"
DONORS_PER_REFERENCE = 6
NOMINAL_PER_DONOR = 300
TOTAL_BUDGET = 1800
MIN_DONOR_CELLS_FOR_RANKING = 300


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def rank(salt, value):
    """Same construction as reference_extension_v1/reference_design.py::rank."""
    return hashlib.sha256((salt + ":" + str(value)).encode()).hexdigest()


def write_json(path, obj):
    with open(path, "x") as f:
        json.dump(obj, f, indent=1, allow_nan=False)
        f.write("\n")


def eligible_obs():
    """Metadata-only eligible population (identical to population B of the screen): adult with recorded age,
    disease normal, suspension cell, 10x assay, lung parenchyma stated or lung tissue with no region recorded."""
    import pandas as pd
    cols = ["study", "dataset", "donor_id", "sample", "assay", LABEL_COL, "core_or_extension", "lung_condition", "tissue",
            "tissue_coarse_unharmonized", "transf_ann_level_3_uncert", "elig_adult", "elig_normal", "elig_cell_10x",
            "region_lung_tissue_parenchyma_or_unspecified"]
    o = pd.read_parquet(OBS, columns=cols)
    assert o.index.is_unique
    o["row"] = range(len(o))
    e = o[o.study.isin(STUDIES) & o.elig_adult & o.elig_normal & o.elig_cell_10x & o.region_lung_tissue_parenchyma_or_unspecified].copy()
    e["study"] = e.study.astype(str)
    e["donor"] = e.donor_id.astype(str)
    e["assay"] = e.assay.astype(str)
    e["label"] = e[LABEL_COL].astype(object).where(e[LABEL_COL].notna(), "<missing>").astype(str)
    e.index = e.index.astype(str)
    e.index.name = "cell_id"
    return e
