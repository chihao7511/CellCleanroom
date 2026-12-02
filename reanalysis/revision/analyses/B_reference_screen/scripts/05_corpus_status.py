#!/usr/bin/env python3
"""Corpus status of atlas datasets and their source studies in the UCE and scCello training lists (exact dataset-ID match).
Runs on the local Mac because the pinned inputs live in the local revision root.
Usage: python3 05_corpus_status.py <revision_root> <outdir>
Source-study -> DOI assignment: study names in obs were matched (first author / senior author + year) to the reference
lists of the atlas papers (PMC11578898, PMC10287567; data/literature/reference_lists.json on the server).
The supplementary study tables of the two papers were NOT machine-read; assignments flagged 'by_name' are therefore
name-based. Studies without a DOI are unpublished/newly generated per the atlas papers and cannot be ID-matched."""
import sys, csv, json, os
root, outdir = sys.argv[1], sys.argv[2]
snap = json.load(open(os.path.join(root, "provenance_validation_v2/sources/cellxgene_collections.json")))
uce = {r["Dataset (CxG ID)"]: r for r in csv.DictReader(open(os.path.join(root, "provenance_work/uce_inventory_v1/training_inventory.csv")))}
scc = {r["cell_dataset_id"]: r for r in csv.DictReader(open(os.path.join(root, "training_corpus_projection_actual_readback_v1/runtime_DATASET_PRESENCE.tsv")), delimiter="\t")}
by_doi = {}
for c in snap:
    if c.get("doi"): by_doi.setdefault(c["doi"].lower(), []).append(c)
ATLAS = {"gut": "f11cb29c-b546-4738-9bd8-66ea621a7bd5", "lung": "6f6d381a-7701-4781-935c-db10d30de293"}
rows = []
for tis, cid in ATLAS.items():
    c = [x for x in snap if x["collection_id"] == cid][0]
    for ds in c["datasets"]:
        d = ds["dataset_id"]
        rows.append(dict(atlas=tis, level="atlas_dataset", study="", doi=c.get("doi"), cxg_collection_id=cid, cxg_collection_published_at=c.get("published_at"),
                         dataset_id=d, in_UCE_list=d in uce, UCE_num_cells=uce.get(d, {}).get("num_cells", ""), in_scCello_list=d in scc, scCello_rows=scc.get(d, {}).get("rows", ""), note=""))
SRC = {
 "gut": {"Elmentaite2021": ["10.1038/s41586-021-03852-1", "10.1016/j.devcel.2020.11.010"], "Martin2019": ["10.1016/j.cell.2019.08.008"], "Kinchen2018": ["10.1016/j.cell.2018.08.067"],
         "Williams2021": ["10.1016/j.cell.2021.05.013"], "Parikh2019": ["10.1038/s41586-019-0992-y"], "Caetano2021": ["10.7554/eLife.62810"], "Chen2021": ["10.1177/00220345221076069"],
         "CostaDaSilva2022": ["10.1016/j.isci.2021.103592"], "Dominguez2022": ["10.1126/science.abl5197"], "He2020GenomeBio": ["10.1186/s13059-020-02210-0"], "Holloway2021": ["10.1016/j.stem.2020.11.008"],
         "Huang2019": ["10.1016/j.cell.2019.10.027"], "Jaeger2021": ["10.1038/s41467-021-22164-6"], "James2020": ["10.1038/s41590-020-0602-z"], "Jeong2021": ["10.1158/1078-0432.CCR-21-0792"],
         "Kim2022": ["10.1038/s41698-022-00251-1"], "Lee2020": ["10.1038/s41588-020-0636-z"], "Li2019": ["10.1038/s41590-018-0294-9"], "Madissoon2019": ["10.1186/s13059-019-1906-x"],
         "Pagella2021": ["10.1016/j.isci.2021.102405"], "Uzzan2022": ["10.1038/s41591-022-01680-y"], "Wang2020": ["10.1084/jem.20191130"], "Yu2021": ["10.1016/j.cell.2021.04.028"],
         "Adult_unpublished": [], "Preterm_unpublished": [],
         "(extended) Kong2023": ["10.1016/j.immuni.2023.01.002"], "(extended) Smillie2019": ["10.1016/j.cell.2019.06.029"], "(extended) GarridoTrigo2023": ["10.1038/s41467-023-40156-6"]},
 "lung": {"Krasnow_2020": ["10.1038/s41586-020-2922-4"], "Banovich_Kropski_2020": ["10.1126/sciadv.aba1972"], "Barbry_Leroy_2020": ["10.1164/rccm.201911-2199OC"],
          "Lafyatis_Rojas_2019": ["10.1183/13993003.02441-2018"], "Meyer_2019": ["10.1186/s13059-019-1906-x"], "Misharin_Budinger_2018": ["10.1164/rccm.201712-2410OC"],
          "Seibold_2020": ["10.1038/s41467-020-16239-z"], "Teichmann_Meyer_2019": ["10.1038/s41591-019-0468-5"], "Nawijn_2021": [], "Jain_Misharin_2021": [], "Misharin_2021": [],
          "(extension) Meyer_2021": ["10.1038/s41588-022-01243-4"], "(extension) Kaminski_2020": ["10.1126/sciadv.aba1983"], "(extension) Schiller_2021": [], "(extension) Tata_unpubl": [],
          "(extension) Gomperts_2021": ["10.1038/s41591-021-01332-7"], "(extension) Peer_Massague_2020": ["10.1038/s41591-019-0750-6"], "(extension) Sheppard_2020": ["10.1038/s41467-020-15647-5"], "(extension) Sims_2019": ["10.1038/s41467-019-12464-3"]},
}
for tis, m in SRC.items():
    for study, dois in m.items():
        if not dois:
            rows.append(dict(atlas=tis, level="source_study", study=study, doi="", cxg_collection_id="", cxg_collection_published_at="", dataset_id="", in_UCE_list="", UCE_num_cells="", in_scCello_list="", scCello_rows="",
                             note="no DOI assigned (unpublished / newly generated / not resolved); cannot be ID-matched as a separate dataset"))
        for doi in dois:
            cols = by_doi.get(doi.lower(), [])
            if not cols:
                rows.append(dict(atlas=tis, level="source_study", study=study, doi=doi, cxg_collection_id="", cxg_collection_published_at="", dataset_id="", in_UCE_list=False, UCE_num_cells="", in_scCello_list=False, scCello_rows="",
                                 note="DOI has no collection in the pinned CELLxGENE snapshot -> no separate CELLxGENE dataset ID to match"))
            for c in cols:
                for ds in c["datasets"]:
                    d = ds["dataset_id"]
                    rows.append(dict(atlas=tis, level="source_study", study=study, doi=doi, cxg_collection_id=c["collection_id"], cxg_collection_published_at=c.get("published_at"), dataset_id=d,
                                     in_UCE_list=d in uce, UCE_num_cells=uce.get(d, {}).get("num_cells", ""), in_scCello_list=d in scc, scCello_rows=scc.get(d, {}).get("rows", ""), note="by_name"))
os.makedirs(outdir, exist_ok=True)
fn = os.path.join(outdir, "corpus_status.tsv")
with open(fn, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()), delimiter="\t"); w.writeheader(); w.writerows(rows)
# compact per-study summary
summ = {}
for r in rows:
    if r["level"] != "source_study": continue
    k = (r["atlas"], r["study"]); s = summ.setdefault(k, dict(dois=set(), n_ds=0, uce=0, scc=0, note=set()))
    if r["doi"]: s["dois"].add(r["doi"])
    if r["dataset_id"]:
        s["n_ds"] += 1; s["uce"] += r["in_UCE_list"] is True; s["scc"] += r["in_scCello_list"] is True
    elif r["note"]: s["note"].add(r["note"].split(" ->")[0].split(" (")[0])
with open(os.path.join(outdir, "corpus_status_by_study.tsv"), "w") as fh:
    fh.write("atlas\tstudy\tdois\tn_cxg_datasets_in_snapshot\tn_in_UCE_list\tn_in_scCello_list\tnote\n")
    for (a, s), v in summ.items():
        fh.write("%s\t%s\t%s\t%d\t%d\t%d\t%s\n" % (a, s, ";".join(sorted(v["dois"])), v["n_ds"], v["uce"], v["scc"], ";".join(sorted(v["note"]))))
print(open(os.path.join(outdir, "corpus_status_by_study.tsv")).read())
print("UCE list n=%d, scCello list n=%d, snapshot collections n=%d" % (len(uce), len(scc), len(snap)))
