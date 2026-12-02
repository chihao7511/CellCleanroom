"""Evaluation-cohort documented-status table (protocol A-v1, section 9). Descriptive; no matcher score used."""
import csv, json, re, sys
import importlib.util
from common import *

spec = importlib.util.spec_from_file_location("fetchmod", ROOT / "scripts/02_fetch_metadata.py")
F = importlib.util.module_from_spec(spec); spec.loader.exec_module(F)
F.DELAY["cellxgene"] = 0.3

COHORTS = [  # name, collection_id, dataset_ids used/named in the paper (None = collection-level only), note
    ("HIHA (Human Immune Health Atlas)", "77f9d7e9-5675-49c3-abed-ce02f39eef1b", ["e522d2cd-7927-4e59-a4ed-064009569279"],
     "dataset version c1ce03ce-4b71-4b8d-b695-c3cec99cdfc2"),
    ("AIDA v2 (Asian Immune Diversity Atlas, data freeze v2)", "ced320a1-29f3-47c1-a735-513c7084d508", ["c838aec3-03ef-4398-b882-0e3912abfff0"],
     "dataset version f89a12c2-7a3b-415b-ab87-bbc550fe17f4"),
    ("OneK1K", "dde06e0f-ab3b-46be-96a2-a8082383c4a1", ["3faad104-2ab8-4434-816d-474d8d2641db"],
     "dataset version 1e44db10-b572-46cc-adae-dcc7acd44ca6"),
    ("Atopic Dermatitis Atlas", "5e143645-177c-45b6-952d-48770e29a54b", ["b0ef440b-e303-4ad2-ada8-ce13336280ba"], ""),
    ("Indonesia PBMC", "d1e0e64d-6d2a-4a3e-b7f4-43ed909a9d9c", ["ca7d95ac-53aa-4a94-8c76-300c608ce6a0"], ""),
    ("Tabula Sapiens", "e5f58829-1a66-40b5-a624-9046778e74f5", "ASSETS:10.1126/science.abl4896", "35 tissue objects in the original 54-asset grid"),
    ("Cross-tissue immune atlas (Dominguez Conde 2022)", "62ef75e4-cbea-454e-a0ce-998ec40223d3", "ASSETS:10.1126/science.abl5197", "4 objects in the original grid"),
    ("GI (Nowicki-Osuch 2023)", "a18474f4-ff1e-4864-af69-270b956cee5b", None, "exact object used by the paper not resolved here; collection-level"),
    ("Ganier skin 2024", "34f12de7-c5e5-4813-a136-832677f98ac8", None, "collection-level; cohort is on SCIENTIFIC_HOLD in the revision"),
]


def main():
    cols = {c["collection_id"]: c for c in load_collections()}
    truth = {}
    for r in read_tsv(RESULTS / "truth_table.tsv"):
        for cid in r["collection_ids"].split(";"):
            truth[cid] = r
    uce = {r["Dataset (CxG ID)"] for r in csv.DictReader(open(DATA / "inputs/uce_training_inventory.csv", newline="", encoding="utf-8"))}
    scc = {r["cell_dataset_id"] for r in read_tsv(DATA / "inputs/sccello_DATASET_PRESENCE.tsv")}
    cites = read_tsv(RESULTS / "geneformer_citation_truth.tsv")
    gf_dois = {c["resolved_doi"]: c for c in cites if c["resolved_doi"]}
    assets = list(csv.DictReader(open(REV / "provenance_work/inputs/assets.csv", newline="", encoding="utf-8")))
    rows = []
    for name, cid, dsets, note in COHORTS:
        c, t = cols[cid], truth[cid]
        api = F.fetch("cellxgene", "collection_" + cid, f"https://api.cellxgene.cziscience.com/curation/v1/collections/{cid}")
        api_ds = {d["dataset_id"]: d for d in json.loads(api)["datasets"]} if api else {}
        all_ids = [d["dataset_id"] for d in c["datasets"]]
        if isinstance(dsets, str):
            dsets = [a["cellxgene_dataset_id"] for a in assets if a["doi"] == dsets.split(":", 1)[1]]
        used = dsets or []
        ds_dates = {d: (api_ds.get(d, {}).get("published_at") or "")[:10] for d in (used or all_ids)}
        ev = {"collection_id": cid, "collection_doi": c["doi"], "cxg_collection_published_at": c["published_at"][:10],
              "n_datasets_in_collection": len(all_ids), "earliest_public_article_date": t["earliest_public_date"],
              "earliest_source": t["earliest_source"],
              "dataset_first_published_at_cxg_api": ds_dates if len(ds_dates) <= 6 else {"min": min(ds_dates.values()), "max": max(ds_dates.values()), "n": len(ds_dates)},
              "cxg_api_accessed": bool(api)}
        geo_dates = [v for v in json.loads(t["linked_gse_public_dates"]).values() if v and v != "FETCH_FAILED"]
        caveat = ("integrative/reuse keyword rule hit " + t["integrative_primary_hits"] + " (over-inclusive heuristic; family not used as a strict negative)"
                  if json.loads(t["integrative_primary_hits"]) else "")

        def post_cutoff(M):
            creg, cart = CUTOFFS[M]["C_reg"], CUTOFFS[M]["C_art"]
            why = []
            if creg and c["published_at"][:10] <= creg: why.append(f"collection on CxG since {c['published_at'][:10]} (<= {creg})")
            if not t["earliest_public_date"]: why.append("no article date")
            elif t["earliest_public_date"] <= cart: why.append(f"article public {t['earliest_public_date']} (<= {cart})")
            if any(g <= cart for g in geo_dates): why.append(f"linked GEO series public {min(geo_dates)} (<= {cart})")
            return (not why), "; ".join(why)

        for M, inv in (("UCE33L", uce), ("scCello", scc)):
            creg = CUTOFFS[M]["C_reg"]
            listed_coll = sorted(set(all_ids) & inv)
            listed_used = sorted(set(used) & inv)
            ok, why = post_cutoff(M)
            if used and len(listed_used) == len(used):
                status, detail = "LISTED", "all used objects are listed dataset IDs"
            elif used and listed_used:
                status, detail = "LISTED", f"study-level: {len(listed_used)}/{len(used)} used objects are listed IDs; the other objects are UNLISTED-AMBIGUOUS (subsets/derived objects of a listed study)"
            elif listed_coll and used and all(ds_dates.get(d, "") > creg for d in used):
                status, detail = "UNLISTED-AMBIGUOUS", (f"used object first published on CxG {max(ds_dates.values())} (after {creg}) and not listed, but an earlier object "
                                                       f"of the same study is LISTED ({';'.join(listed_coll)}); cell-level overlap between the objects not established here")
            elif listed_coll:
                status, detail = "UNLISTED-AMBIGUOUS", f"study LISTED via object(s) {';'.join(listed_coll)}; the object used by the paper was not identified here (LISTED if it is that object)"
            elif ok:
                status, detail = "POST-CUTOFF", "collection and article both dated after the inventory cutoffs; no dataset ID listed"
            else:
                status, detail = "UNLISTED-AMBIGUOUS", why
            rows.append({"cohort": name, "model": M, "status": status, "status_detail": detail, "caveat": caveat if status == "POST-CUTOFF" else "",
                         "family_label_in_validation": t[f"{M}_label"],
                         "family_label_reasons": t[f"{M}_reasons"], "n_used_objects": len(used), "n_used_objects_listed": len(listed_used),
                         "listed_dataset_ids_in_collection": ";".join(listed_coll), "inventory_cutoff": f"C_reg={creg}; C_art={CUTOFFS[M]['C_art']}",
                         "evidence": json.dumps(ev), "note": note})
        related = {c["doi"] or "", *t["preprint_dois"].split(";"), *t["published_dois"].split(";")} - {""}
        hit = sorted(related & set(gf_dois))
        ok, why = post_cutoff("GeneformerV1")
        if hit:
            status, detail = "LISTED", "cited in Supplementary Table 1: " + gf_dois[hit[0]]["citation_id"]
        elif ok:
            status, detail = "POST-CUTOFF", "earliest public article date after 2021-12-31; corpus documented as assembled by June 2021"
        else:
            status, detail = "UNLISTED-AMBIGUOUS", why + "; not among resolved citations; corpus also drew on PanglaoDB and 10x datasets that are not enumerated per study"
        rows.append({"cohort": name, "model": "GeneformerV1", "status": status, "status_detail": detail, "caveat": caveat if status == "POST-CUTOFF" else "",
                     "family_label_in_validation": t["GeneformerV1_label"],
                     "family_label_reasons": t["GeneformerV1_reasons"], "n_used_objects": len(used), "n_used_objects_listed": "",
                     "listed_dataset_ids_in_collection": "", "inventory_cutoff": "corpus assembled by June 2021; C_art=2021-12-31",
                     "evidence": json.dumps(ev), "note": note})
    # Pancreas GSE84133 (Baron 2016): not a CxG collection in the snapshot
    in_cxg = [c["collection_id"] for c in cols.values() if "GSE84133" in json.dumps(c.get("links")) or norm_doi(c.get("doi")) == "10.1016/j.cels.2016.08.011"]
    baron = [c for c in cites if c["citation"].startswith("Baron, M.")]
    uce_rows = [r for r in csv.DictReader(open(DATA / "inputs/uce_training_inventory.csv", newline="", encoding="utf-8"))
                if "GSE84133" in r["Link to Dataset if not CXG"] or "baron" in r["Dataset (CxG ID)"].lower()]
    ev = {"geo_accession": "GSE84133", "article_doi": "10.1016/j.cels.2016.08.011", "cxg_collections_linking_it_in_snapshot": in_cxg,
          "uce_rows_naming_it": len(uce_rows), "geneformer_citation": baron[0]["citation"] if baron else "",
          "geneformer_citation_resolved_doi": baron[0]["resolved_doi"] if baron else ""}
    for M in ("UCE33L", "scCello"):
        rows.append({"cohort": "Pancreas GSE84133 (Baron 2016)", "model": M,
                     "status": "UNLISTED-AMBIGUOUS", "status_detail": "public since 2016 (before cutoff); no CxG object and no named non-CxG source for it in the inventory; re-use inside another listed object not excluded", "caveat": "",
                     "family_label_in_validation": "not a CxG family", "family_label_reasons": "", "n_used_objects": 1, "n_used_objects_listed": 0,
                     "listed_dataset_ids_in_collection": "", "inventory_cutoff": f"C_reg={CUTOFFS[M]['C_reg']}", "evidence": json.dumps(ev), "note": "GEO series, not CxG"})
    rows.append({"cohort": "Pancreas GSE84133 (Baron 2016)", "model": "GeneformerV1",
                 "status": "LISTED" if baron else "UNLISTED-AMBIGUOUS", "status_detail": ("cited in Supplementary Table 1: " + baron[0]["citation_id"]) if baron else "", "caveat": "",
                 "family_label_in_validation": "POSITIVE citation" if baron and baron[0]["label"] == "POSITIVE" else "citation not evaluable",
                 "family_label_reasons": "", "n_used_objects": 1, "n_used_objects_listed": "", "listed_dataset_ids_in_collection": "",
                 "inventory_cutoff": "corpus assembled by June 2021", "evidence": json.dumps(ev), "note": "GEO series, not CxG"})
    for r in rows:
        r["interpretation_limit"] = "documented study/dataset-level corpus membership only; rows actually sampled by the checkpoint UNKNOWN"
    write_tsv(RESULTS / "cohort_status.tsv", rows)
    for r in rows:
        print(f"{r['cohort'][:30]:30s} {r['model']:13s} {r['status']:19s} {r['status_detail'][:150]} {('| CAVEAT ' + r['caveat'][:70]) if r['caveat'] else ''}")


if __name__ == "__main__":
    main()
