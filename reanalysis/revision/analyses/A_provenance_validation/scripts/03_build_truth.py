"""Build truth labels, query records and disclosure records (protocol A-v1, sections 3-5, 8). No matcher use."""
import csv, datetime, json, re, sys
from collections import Counter, defaultdict
import importlib.util
from common import *

spec = importlib.util.spec_from_file_location("fetchmod", ROOT / "scripts/02_fetch_metadata.py")
F = importlib.util.module_from_spec(spec); spec.loader.exec_module(F)   # cache readers (no new requests expected)
BUILT = DATA / "built"; BUILT.mkdir(exist_ok=True)
RESULTS.mkdir(exist_ok=True)
REC_FIELDS = ["record_id", "source", "dataset_name", "role", "training_disclosure", "doi", "pmid", "geo_accession",
              "cellxgene_dataset_id", "organism", "tissue", "disease", "assay", "n_cells", "n_samples", "year",
              "authors", "title", "url"]
MONTHS = {m: i for i, m in enumerate("jan feb mar apr may jun jul aug sep oct nov dec".split(), 1)}


def crossref_dates(m):
    out = {}
    for k in ("posted", "published-online", "published-print", "published", "issued", "created"):
        parts = ((m.get(k) or {}).get("date-parts") or [[None]])[0]
        d = complete_date(parts)
        if d:
            out[k] = d
    return out


def pubmed_date(text):
    m = re.match(r"^(\d{4})(?:[ /]([A-Za-z]{3}|\d{1,2}))?(?:[ /](\d{1,2}))?", (text or "").strip())
    if not m:
        return None
    mon = m.group(2)
    mon = MONTHS.get(mon.lower(), None) if mon and not mon.isdigit() else (int(mon) if mon else 1)
    return complete_date([int(m.group(1)), mon or 1, int(m.group(3)) if m.group(3) and mon else 1])


def article_info(doi, cxg_meta=None):
    """All dated evidence for a DOI; earliest public date per protocol section 3."""
    dates, info = [], {"doi": doi, "crossref_found": False, "pmid": "", "preprint_dois": [], "published_dois": []}
    m = F.crossref(doi)
    if m:
        info["crossref_found"] = True
        info["title"] = " ".join((m.get("title") or [""])[0].split())
        info["authors_raw"] = m.get("author") or []
        info["type"] = m.get("type", "")
        info["journal"] = (m.get("container-title") or [""])[0] if m.get("container-title") else (m.get("institution") or [{}])[0].get("name", "")
        info["issued_year"] = str((((m.get("issued") or {}).get("date-parts") or [[None]])[0] or [None])[0] or "")
        info["volume"], info["page"] = m.get("volume", ""), m.get("page", "") or m.get("article-number", "")
        dates += [(d, "crossref:" + k) for k, d in crossref_dates(m).items()]
        rel = m.get("relation") or {}
        for r in rel.get("has-preprint", []):
            if r.get("id-type") == "doi":
                p = norm_doi(r["id"]); info["preprint_dois"].append(p)
                pm = F.crossref(p)
                if pm:
                    dates += [(d, f"crossref_preprint[{p}]:" + k) for k, d in crossref_dates(pm).items()]
        for r in rel.get("is-preprint-of", []):
            if r.get("id-type") == "doi":
                info["published_dois"].append(norm_doi(r["id"]))
    for c in F.biorxiv_pubs(doi):
        if c.get("preprint_date"):
            dates.append((c["preprint_date"], f"{c['_server']}_pubs:preprint_date"))
        if c.get("preprint_doi") and norm_doi(c["preprint_doi"]) != doi:
            info["preprint_dois"].append(norm_doi(c["preprint_doi"]))
        if c.get("published_doi") and norm_doi(c["published_doi"]) != doi:
            info["published_dois"].append(norm_doi(c["published_doi"]))
    if doi.startswith("10.1101/"):
        for c in F.biorxiv_details(doi):
            if c.get("date"):
                dates.append((c["date"], f"{c['_server']}_details:v{c.get('version')}"))
    pm = F.pubmed(doi)
    info["pmid_candidates"] = pm["pmids"]
    if pm["summary"]:
        s = pm["summary"]; info["pmid"] = s.get("uid", "")
        for k in ("epubdate", "pubdate"):
            d = pubmed_date(s.get(k))
            if d:
                dates.append((d, "pubmed:" + k))
        for h in s.get("history") or []:
            d = pubmed_date((h.get("date") or "").replace("/", " "))
            if h.get("pubstatus") == "entrez" and d:
                dates.append((d, "pubmed:entrez"))
            if h.get("pubstatus") in ("received", "accepted") and d:
                info["pubmed_" + h["pubstatus"]] = d   # recorded, not used
    if cxg_meta:
        y, mo, da = cxg_meta.get("published_year"), cxg_meta.get("published_month"), cxg_meta.get("published_day")
        d = complete_date([y, mo, da]) if y else None
        if d:
            dates.append((d, "cxg_publisher_metadata"))
    info["preprint_dois"] = sorted(set(info["preprint_dois"])); info["published_dois"] = sorted(set(info["published_dois"]))
    info["all_dates"] = sorted(set(dates))
    info["earliest_public_date"], info["earliest_source"] = (min(dates) if dates else ("", ""))
    return info


def parse_geo(acc):
    soft, summ = F.geo(acc)
    if not soft or "!Series_geo_accession" not in soft:
        return None
    g = {"accession": acc, "contributors": [], "pubmed": [], "super_of": [], "sub_of": [], "n_samples": 0, "taxids": set()}
    for line in soft.splitlines():
        if " = " not in line:
            continue
        k, v = line.split(" = ", 1); v = v.strip()
        if k == "!Series_title": g["title"] = " ".join(v.split())
        elif k == "!Series_status":
            m = re.match(r"Public on (\w{3}) (\d{1,2}) (\d{4})", v)
            g["public_date"] = complete_date([int(m.group(3)), MONTHS[m.group(1).lower()], int(m.group(2))]) if m else ""
        elif k == "!Series_contributor":
            parts = [p.strip() for p in v.split(",")]
            if parts and parts[-1]: g["contributors"].append(parts[-1])
        elif k == "!Series_pubmed_id": g["pubmed"].append(v)
        elif k == "!Series_sample_id": g["n_samples"] += 1
        elif k == "!Series_sample_taxid": g["taxids"].add(v)
        elif k == "!Series_relation":
            if v.startswith("SuperSeries of"): g["super_of"].append(v)
            if v.startswith("SubSeries of"): g["sub_of"].append(v)
    g["taxon"] = "; ".join(sorted(t.strip() for t in (summ or {}).get("taxon", "").split(";") if t.strip()))
    g["taxids"] = sorted(g["taxids"]); g["gds_summary_found"] = bool(summ)
    return g


def flags(text, patterns):
    return [p for p in patterns if re.search(p, text, flags=re.I)]


def parse_citation(c):
    out = {"citation": c, "first_surname": "", "year": "", "volume": "", "page": "", "title_span": c, "parse_ok": False,
           "literal_doi": ""}
    m = re.search(r"10\.\d{4,9}/[^\s]+", c)
    if m: out["literal_doi"] = norm_doi(m.group(0).rstrip("."))
    ys = re.findall(r"\((\d{4})\)", c)
    if ys: out["year"] = ys[-1]
    m = re.search(r"\s(\d+),\s*([^\s()]*)\s*\(\d{4}\)", c) or re.search(r"vol\.\s*(\d+)()\s*\(\d{4}\)", c)
    if m:
        out["volume"] = m.group(1); out["page"] = re.split(r"[–-]", m.group(2))[0] if m.group(2) else ""
    if " et al. " in c:
        prefix, rest = c.split(" et al. ", 1)
    else:
        auth = r"(?:[^\W\d_][^,.&]*?, (?:[A-Z]\.-?\s?)+)"
        m = re.match(rf"^(?:{auth}(?:,\s|&\s)?)+", c)
        prefix, rest = (m.group(0), c[m.end():]) if m else ("", "")
    if prefix and rest:
        out["first_surname"] = prefix.split(",")[0].strip()
        m = re.match(r"^(.*?[.?!])(?:\s|$)", rest)
        if m:
            out["title_span"] = m.group(1).rstrip(".").strip(); out["parse_ok"] = True
    return out


def resolve_citation(pc):
    """Protocol section 8 acceptance rule; no title similarity."""
    if pc["literal_doi"]:
        return pc["literal_doi"], "LITERAL_DOI"
    if not pc["parse_ok"] or not pc["first_surname"] or not pc["year"]:
        return "", "NOT_PARSEABLE"
    import urllib.parse
    t = F.fetch("crossref_search", pc["citation"],
                "https://api.crossref.org/works?rows=5&query.bibliographic=" + urllib.parse.quote(pc["citation"]))
    if not t:
        return "", "SEARCH_FAILED"
    try:
        items = json.loads(t)["message"]["items"]
    except Exception:
        return "", "SEARCH_FAILED"
    for it in items:
        au = it.get("author") or []
        if not au or fold(au[0].get("family", "")).replace("-", " ") != fold(pc["first_surname"]).replace("-", " "):
            continue
        years = {str(((it.get(k) or {}).get("date-parts") or [[None]])[0][0]) for k in ("published-print", "published-online", "issued", "published")}
        if pc["year"] not in years:
            continue
        page = (it.get("page") or "").split("-")[0]
        vol_ok = pc["volume"] and str(it.get("volume", "")) == pc["volume"]
        page_ok = pc["page"] and pc["page"].lower() in {page.lower(), str(it.get("article-number", "")).lower()}
        if vol_ok or page_ok:
            return norm_doi(it["DOI"]), "CROSSREF_BIBLIOGRAPHIC_ACCEPTED"
    return "", "NO_CANDIDATE_ACCEPTED"


def main():
    collections = load_collections()
    fams = build_families(collections)
    scope = [f for f in fams if f["in_scope"]]
    ds2fam = {d: f["family_id"] for f in fams for d in f["dataset_ids"]}
    ds_meta = {d["dataset_id"]: (c, d) for c in collections for d in c["datasets"]}
    uce = list(csv.DictReader(open(DATA / "inputs/uce_training_inventory.csv", newline="", encoding="utf-8")))
    scc = read_tsv(DATA / "inputs/sccello_DATASET_PRESENCE.tsv")
    gf = list(csv.DictReader(open(DATA / "inputs/geneformer_inventory.csv", newline="", encoding="utf-8")))
    INV = {"UCE33L": {r["Dataset (CxG ID)"] for r in uce}, "scCello": {r["cell_dataset_id"] for r in scc}}

    # ---- article + GEO evidence per in-scope family
    art, geo = {}, {}
    for f in scope:
        metas = [c.get("publisher_metadata") for c in f["members"] if c.get("publisher_metadata")]
        art[f["family_id"]] = article_info(f["doi"], metas[0] if metas else None) if f["doi"] else None
        for g in f["gse"]:
            if g not in geo:
                geo[g] = parse_geo(g)

    # ---- Geneformer citations
    cites = sorted({r["Source"] for r in gf})
    cite_rows, cite_by_text = [], {}
    for i, c in enumerate(cites, 1):
        pc = parse_citation(c)
        pc["citation_id"] = f"GC{i:03d}"; pc["n_inventory_rows"] = sum(r["Source"] == c for r in gf)
        pc["is_article"] = not c.startswith("Datasets. 10x Genomics")
        pc["resolved_doi"], pc["resolution"] = resolve_citation(pc) if pc["is_article"] else ("", "NOT_AN_ARTICLE")
        pc["info"] = article_info(pc["resolved_doi"]) if pc["resolved_doi"] else None
        if pc["info"] and not pc["info"]["crossref_found"]:
            pc["resolution"] += "_BUT_NO_CROSSREF_RECORD"
        pc["evaluable"] = bool(pc["info"] and pc["info"]["crossref_found"])
        cite_rows.append(pc); cite_by_text[c] = pc
    gf_dois = set()
    for pc in cite_rows:
        if pc["evaluable"]:
            gf_dois |= {pc["resolved_doi"], *pc["info"]["preprint_dois"], *pc["info"]["published_dois"]}

    # ---- labels
    truth = []
    for f in scope:
        a = art[f["family_id"]]
        text = " ".join([*(c["name"] or "" for c in f["members"]), *(c.get("description") or "" for c in f["members"]),
                         (a or {}).get("title", "") or ""])
        prim, broad = flags(text, PRIMARY_PATTERNS), flags(text, PRIMARY_PATTERNS + BROAD_EXTRA)
        pub_dates = [p[:10] for p in f["published_at"]]
        geo_dates = {g: (geo[g] or {}).get("public_date", "") if geo.get(g) else "FETCH_FAILED" for g in f["gse"]}
        row = {"family_id": f["family_id"], "family_key": f["family_key"], "doi": f["doi"],
               "collection_ids": ";".join(f["collection_ids"]), "collection_names": " || ".join(f["collection_names"]),
               "n_datasets": f["n_datasets"], "n_human_datasets": f["n_human_datasets"], "organisms": "; ".join(f["organisms"]),
               "cxg_published_at_min": min(pub_dates), "cxg_published_at_max": max(pub_dates),
               "crossref_found": bool(a and a["crossref_found"]), "article_title": (a or {}).get("title", ""),
               "article_type": (a or {}).get("type", ""), "pmid": (a or {}).get("pmid", ""),
               "earliest_public_date": (a or {}).get("earliest_public_date", ""),
               "earliest_source": (a or {}).get("earliest_source", ""),
               "all_dates": json.dumps((a or {}).get("all_dates", [])),
               "preprint_dois": ";".join((a or {}).get("preprint_dois", [])),
               "published_dois": ";".join((a or {}).get("published_dois", [])),
               "pubmed_received_not_used": (a or {}).get("pubmed_received", ""),
               "linked_gse": ";".join(f["gse"]), "linked_gse_public_dates": json.dumps(geo_dates),
               "integrative_primary_hits": json.dumps(prim), "integrative_broad_hits": json.dumps(broad),
               "tissues": "; ".join(f["tissues"])}
        for M in ("UCE33L", "scCello", "GeneformerV1"):
            creg, cart = CUTOFFS[M]["C_reg"], CUTOFFS[M]["C_art"]
            listed = sorted(set(f["dataset_ids"]) & INV[M]) if M in INV else []
            row[f"{M}_n_listed_datasets"] = len(listed) if M in INV else ""
            reasons = []
            if creg and min(pub_dates) <= creg: reasons.append("EARLIER_UNLISTED")
            if not f["doi"]: reasons.append("NO_DOI")
            elif not row["earliest_public_date"]: reasons.append("NO_ARTICLE_DATE")
            elif row["earliest_public_date"] <= cart: reasons.append("ARTICLE_NOT_AFTER_CUTOFF")
            if any(v == "FETCH_FAILED" or v == "" for v in geo_dates.values()): reasons.append("LINKED_GEO_FETCH_FAILED")
            if any(v not in ("FETCH_FAILED", "") and v <= cart for v in geo_dates.values()): reasons.append("GEO_PUBLIC_BEFORE_CUTOFF")
            if prim: reasons.append("INTEGRATIVE_FLAG")
            reasons_broad = reasons + (["INTEGRATIVE_FLAG_BROAD_ONLY"] if broad and not prim else [])
            if M == "GeneformerV1":
                related = {f["doi"], *((a or {}).get("preprint_dois", [])), *((a or {}).get("published_dois", []))} - {""}
                if related & gf_dois:
                    label = "CITED_IN_INVENTORY_NOT_USED_AS_CXG_QUERY"; reasons = ["DOI_AMONG_RESOLVED_CITATIONS"]; reasons_broad = reasons
                else:
                    label = "STRICT_NEGATIVE" if not reasons else "NOT_USED"
            else:
                label = "POSITIVE" if listed else ("STRICT_NEGATIVE" if not reasons else "AMBIGUOUS")
                if listed: reasons, reasons_broad = [], []
            row[f"{M}_label"] = label
            row[f"{M}_reasons"] = ";".join(reasons)
            row[f"{M}_label_broad_rule"] = label if label != "STRICT_NEGATIVE" or not (broad and not prim) else ("AMBIGUOUS" if M != "GeneformerV1" else "NOT_USED")
        truth.append(row)

    # ---- hard-negative strata (protocol section 7)
    def akeys(f):
        a = art[f["family_id"]]
        raw = (a or {}).get("authors_raw") or []
        if not raw:
            raw = next((c["publisher_metadata"].get("authors") or [] for c in f["members"] if c.get("publisher_metadata")), [])
        return author_keys(raw)
    fam_by_id = {f["family_id"]: f for f in scope}
    for M in ("UCE33L", "scCello", "GeneformerV1"):
        if M == "GeneformerV1":
            pos_tissues = None
            pos_authors = {k for pc in cite_rows if pc["evaluable"] for k in author_keys(pc["info"].get("authors_raw") or [])}
        else:
            pos = [fam_by_id[r["family_id"]] for r in truth if r[f"{M}_label"] == "POSITIVE"]
            pos_tissues = {t for f in pos for t in f["tissues"]}
            pos_authors = {k for f in pos for k in akeys(f)}
        for r in truth:
            f = fam_by_id[r["family_id"]]
            ks = akeys(f)
            fl = {ks[0], ks[-1]} if ks else set()
            r[f"{M}_hard_A"] = bool(fl & pos_authors)
            r[f"{M}_hard_T"] = "" if pos_tissues is None else bool(set(f["tissues"]) & pos_tissues)
            r[f"{M}_stratum"] = "A" if r[f"{M}_hard_A"] else ("T_only" if r[f"{M}_hard_T"] is True else ("easy" if pos_tissues is not None else "not_A"))
    write_tsv(RESULTS / "truth_table.tsv", truth)

    # ---- query records
    def fam_authors(raw):
        return "; ".join(author_families(raw))
    q_pub, q_geo, qmap = [], [], []
    for f in scope:
        a = art[f["family_id"]]
        if a and a["crossref_found"]:
            rid = "QPUB_" + f["family_id"]
            q_pub.append({"record_id": rid, "source": "Crossref/PubMed publication view", "role": "atlas", "doi": f["doi"],
                          "pmid": a["pmid"], "year": a["issued_year"], "authors": fam_authors(a["authors_raw"]), "title": a["title"]})
            qmap.append({"record_id": rid, "view": "PUB", "unit_id": f["family_id"], "unit_type": "cxg_family"})
        linked = [geo[g] for g in f["gse"] if geo.get(g)]
        if linked:
            supers = [g for g in linked if g["super_of"]]
            chosen = supers[0] if len(supers) == 1 else min(linked, key=lambda g: int(g["accession"][3:]))
            rid = "QGEO_" + f["family_id"]
            q_geo.append({"record_id": rid, "source": "NCBI GEO repository view", "role": "atlas",
                          "geo_accession": chosen["accession"], "pmid": chosen["pubmed"][0] if chosen["pubmed"] else "",
                          "organism": chosen["taxon"], "n_samples": chosen["n_samples"], "year": (chosen.get("public_date") or "")[:4],
                          "authors": "; ".join(chosen["contributors"]), "title": chosen.get("title", "")})
            qmap.append({"record_id": rid, "view": "GEO", "unit_id": f["family_id"], "unit_type": "cxg_family",
                         "note": f"chosen {chosen['accession']} of {len(f['gse'])} linked ({len(linked)} fetched); superseries={bool(chosen['super_of'])}"})
    for pc in cite_rows:
        if pc["evaluable"]:
            a = pc["info"]; rid = "QPUB_" + pc["citation_id"]
            q_pub.append({"record_id": rid, "source": "Crossref/PubMed publication view", "role": "atlas", "doi": pc["resolved_doi"],
                          "pmid": a["pmid"], "year": a["issued_year"], "authors": fam_authors(a["authors_raw"]), "title": a["title"]})
            qmap.append({"record_id": rid, "view": "PUB", "unit_id": pc["citation_id"], "unit_type": "geneformer_citation"})
    for name, rows in (("queries_PUB.csv", q_pub), ("queries_GEO.csv", q_geo)):
        with open(BUILT / name, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=REC_FIELDS, extrasaction="ignore"); w.writeheader(); w.writerows(rows)
    write_tsv(BUILT / "query_map.tsv", qmap, ["record_id", "view", "unit_id", "unit_type", "note"])

    # ---- disclosure records
    dmap = []
    def resolved_fields(did):
        c, d = ds_meta[did]
        pm = c.get("publisher_metadata") or {}
        lab = lambda k: "; ".join(sorted({x["label"] for x in d.get(k) or []}))
        return {"doi": norm_doi(c.get("doi")), "title": c["name"], "authors": fam_authors(pm.get("authors")),
                "year": str(pm.get("published_year") or ""), "organism": lab("organism"), "tissue": lab("tissue"),
                "disease": lab("disease"), "assay": lab("assay"), "url": c.get("collection_url", "")}
    uce_ap, uce_rr = [], []
    for i, r in enumerate(uce, 1):
        did = r["Dataset (CxG ID)"]; cxg = r["From CZI Cell X Gene Census"] == "yes"
        base = {"source": "UCE Supplementary Table 16", "role": "corpus", "training_disclosure": "full",
                "organism": UCE_SPECIES[r["species"]], "n_cells": r["num_cells"]}
        if cxg:
            base.update({"cellxgene_dataset_id": did, "dataset_name": r["CZI Cell X Gene Dataset Title"],
                         "title": r["CZI Cell X Gene Census Collection Title"]})
        else:
            link = r["Link to Dataset if not CXG"]
            m = re.search(r"GSE\d+", link)
            base.update({"dataset_name": did, "title": r["Dataset Source if not CXG"], "url": link,
                         "geo_accession": m.group(0) if m else ""})
        ap = dict(base, record_id=f"UCE_AP_{i:04d}"); uce_ap.append(ap)
        rr = dict(base, record_id=f"UCE_RR_{i:04d}")
        if did in ds_meta:
            rr.update(resolved_fields(did))
        uce_rr.append(rr)
        for rec, cond in ((ap, "AS_PUBLISHED"), (rr, "REGISTRY_RESOLVED")):
            dmap.append({"record_id": rec["record_id"], "model": "UCE33L", "condition": cond, "inventory_key": did,
                         "unit_id": ds2fam.get(did, ""), "resolved_in_snapshot": did in ds_meta})
    scc_ap, scc_rr = [], []
    for r in scc:
        did = r["cell_dataset_id"]
        base = {"source": "scCello public pretraining corpus (dataset IDs)", "role": "corpus", "training_disclosure": "full",
                "cellxgene_dataset_id": did}
        ap = dict(base, record_id="scCello_AP:" + did); scc_ap.append(ap)
        rr = dict(base, record_id="scCello_RR:" + did)
        if did in ds_meta:
            rr.update(resolved_fields(did))
        scc_rr.append(rr)
        for rec, cond in ((ap, "AS_PUBLISHED"), (rr, "REGISTRY_RESOLVED")):
            dmap.append({"record_id": rec["record_id"], "model": "scCello", "condition": cond, "inventory_key": did,
                         "unit_id": ds2fam.get(did, ""), "resolved_in_snapshot": did in ds_meta})
    gf_ap, gf_cr = [], []
    for i, r in enumerate(gf, 1):
        pc = cite_by_text[r["Source"]]
        base = {"source": "Geneformer Supplementary Table 1", "role": "corpus", "training_disclosure": "full",
                "organism": "Homo sapiens", "tissue": r["Organ_major"], "assay": r["Platform"], "n_cells": r["Total_cells"],
                "title": pc["title_span"], "authors": pc["first_surname"], "year": pc["year"]}
        ap = dict(base, record_id=f"GF_AP_{i:04d}"); gf_ap.append(ap)
        cr = dict(base, record_id=f"GF_CR_{i:04d}")
        if pc["evaluable"]:
            a = pc["info"]
            cr.update({"doi": pc["resolved_doi"], "title": a["title"], "authors": fam_authors(a["authors_raw"]), "year": a["issued_year"]})
        gf_cr.append(cr)
        for rec, cond in ((ap, "AS_PUBLISHED"), (cr, "CITATION_RESOLVED")):
            dmap.append({"record_id": rec["record_id"], "model": "GeneformerV1", "condition": cond, "inventory_key": r["Dataset_ID"],
                         "unit_id": pc["citation_id"], "resolved_in_snapshot": pc["evaluable"]})
    for name, rows in (("disclosure_UCE33L_AS_PUBLISHED.csv", uce_ap), ("disclosure_UCE33L_REGISTRY_RESOLVED.csv", uce_rr),
                       ("disclosure_scCello_AS_PUBLISHED.csv", scc_ap), ("disclosure_scCello_REGISTRY_RESOLVED.csv", scc_rr),
                       ("disclosure_GeneformerV1_AS_PUBLISHED.csv", gf_ap), ("disclosure_GeneformerV1_CITATION_RESOLVED.csv", gf_cr)):
        with open(BUILT / name, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=REC_FIELDS, extrasaction="ignore"); w.writeheader(); w.writerows(rows)
    write_tsv(BUILT / "disclosure_map.tsv", dmap)
    cite_out = [{k: v for k, v in pc.items() if k != "info"} | {
        "resolved_title": (pc["info"] or {}).get("title", ""), "resolved_first_author": (author_families((pc["info"] or {}).get("authors_raw"))[:1] or [""])[0],
        "resolved_issued_year": (pc["info"] or {}).get("issued_year", ""), "resolved_volume": (pc["info"] or {}).get("volume", ""),
        "resolved_page": (pc["info"] or {}).get("page", ""), "label": "POSITIVE" if pc["evaluable"] else "NOT_EVALUABLE"} for pc in cite_rows]
    write_tsv(RESULTS / "geneformer_citation_truth.tsv", cite_out)
    write_tsv(RESULTS / "geo_series_evidence.tsv", [
        {"accession": g, "fetched": bool(v), "title": (v or {}).get("title", ""), "public_date": (v or {}).get("public_date", ""),
         "taxon": (v or {}).get("taxon", ""), "n_samples": (v or {}).get("n_samples", ""), "n_contributors": len((v or {}).get("contributors", [])),
         "is_superseries": bool((v or {}).get("super_of")), "is_subseries": bool((v or {}).get("sub_of")),
         "pubmed_ids": ";".join((v or {}).get("pubmed", []))} for g, v in sorted(geo.items(), key=lambda kv: int(kv[0][3:]))])

    # ---- counts
    summary = {"created_utc": utcnow(), "families_total": len(fams), "families_in_scope": len(scope),
               "families_out_of_scope_non_human": len(fams) - len(scope),
               "collections_total": len(collections), "in_scope_with_doi": sum(bool(f["doi"]) for f in scope),
               "in_scope_crossref_found": sum(r["crossref_found"] for r in truth),
               "in_scope_with_pmid": sum(bool(r["pmid"]) for r in truth),
               "in_scope_with_gse_link": sum(bool(f["gse"]) for f in scope),
               "gse_total": len(geo), "gse_fetch_failed": sorted(g for g, v in geo.items() if not v),
               "query_records": {"PUB_cxg": sum(q["record_id"].startswith("QPUB_F") for q in q_pub), "GEO_cxg": len(q_geo),
                                 "PUB_geneformer_citations": sum(q["record_id"].startswith("QPUB_GC") for q in q_pub)},
               "labels": {}, "reasons": {}, "strata_among_strict_negatives": {}, "labels_broad_rule": {},
               "geneformer_citations": dict(Counter(pc["resolution"] for pc in cite_rows)),
               "geneformer_citations_total": len(cite_rows),
               "geneformer_article_citations": sum(pc["is_article"] for pc in cite_rows),
               "geneformer_evaluable": sum(pc["evaluable"] for pc in cite_rows),
               "geneformer_title_parse_ok": sum(pc["parse_ok"] for pc in cite_rows),
               "disclosure_records": {"UCE33L": len(uce_ap), "scCello": len(scc_ap), "GeneformerV1": len(gf_ap)}}
    for M in ("UCE33L", "scCello", "GeneformerV1"):
        summary["labels"][M] = dict(Counter(r[f"{M}_label"] for r in truth))
        summary["labels_broad_rule"][M] = dict(Counter(r[f"{M}_label_broad_rule"] for r in truth))
        rc = Counter()
        for r in truth:
            if r[f"{M}_label"] in ("AMBIGUOUS", "NOT_USED"):
                rc.update(r[f"{M}_reasons"].split(";"))
        summary["reasons"][M] = dict(rc)
        summary["strata_among_strict_negatives"][M] = dict(Counter(r[f"{M}_stratum"] for r in truth if r[f"{M}_label"] == "STRICT_NEGATIVE"))
    (RESULTS / "label_counts.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
