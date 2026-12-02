"""Fetch independent publication (Crossref, bioRxiv/medRxiv, PubMed) and repository (GEO) metadata.
Raw responses are cached under data/raw/<source>/; every request is appended to data/NETWORK_LEDGER.tsv.
Generic User-Agent, no personal identifiers. Re-running only fetches what is missing."""
import csv, hashlib, json, re, sys, time, urllib.parse, urllib.request, urllib.error
from common import *

UA = "metadata-research-client/1.0 (python-urllib)"
RAW = DATA / "raw"
LEDGER = DATA / "NETWORK_LEDGER.tsv"
DELAY = {"crossref": 0.12, "crossref_search": 0.25, "biorxiv": 0.2, "pubmed_search": 0.4, "pubmed_summary": 0.4,
         "geo_soft": 0.4, "gds_search": 0.4, "gds_summary": 0.4}
_last = {}


def safe(key):
    return re.sub(r"[^A-Za-z0-9._-]", "_", key)[:150] + "_" + hashlib.sha1(key.encode()).hexdigest()[:8]


def fetch(source, key, url, binary_ok=False):
    """Return cached/fetched text or None. 404 is cached as a definite miss."""
    d = RAW / source
    d.mkdir(parents=True, exist_ok=True)
    path, miss = d / (safe(key) + ".txt"), d / (safe(key) + ".MISS")
    if path.exists():
        return path.read_text(encoding="utf-8")
    if miss.exists():
        return None
    status, body, err = None, None, ""
    for attempt in range(4):
        wait = DELAY.get(source, 0.3) - (time.time() - _last.get(source.split("_")[0], 0))
        if wait > 0:
            time.sleep(wait)
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "*/*"})
            with urllib.request.urlopen(req, timeout=40) as r:
                status, body = r.status, r.read().decode("utf-8", "replace")
            _last[source.split("_")[0]] = time.time()
            break
        except urllib.error.HTTPError as e:
            status, err = e.code, str(e)
            _last[source.split("_")[0]] = time.time()
            if e.code == 404:
                break
            time.sleep(2 + 3 * attempt)
        except Exception as e:  # network errors
            status, err = "ERR", repr(e)[:200]
            time.sleep(2 + 3 * attempt)
    new = not LEDGER.exists()
    with LEDGER.open("a", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        if new:
            w.writerow(["accessed_utc", "source", "key", "url", "status", "bytes", "sha256", "error"])
        w.writerow([utcnow(), source, key, url, status, len(body.encode()) if body else 0,
                    hashlib.sha256(body.encode()).hexdigest() if body else "", err])
    if body is not None and status == 200:
        path.write_text(body, encoding="utf-8")
        return body
    if status == 404:
        miss.write_text(str(status))
    return None


def crossref(doi):
    t = fetch("crossref", doi, "https://api.crossref.org/works/" + urllib.parse.quote(doi, safe="/"))
    try:
        return json.loads(t)["message"] if t else None
    except Exception:
        return None


def biorxiv_pubs(doi):
    out = []
    for server in ("biorxiv", "medrxiv"):
        t = fetch("biorxiv", f"pubs_{server}_{doi}", f"https://api.biorxiv.org/pubs/{server}/{doi}")
        try:
            out += [dict(c, _server=server) for c in json.loads(t).get("collection", [])] if t else []
        except Exception:
            pass
    return out


def biorxiv_details(doi):
    out = []
    for server in ("biorxiv", "medrxiv"):
        t = fetch("biorxiv", f"details_{server}_{doi}", f"https://api.biorxiv.org/details/{server}/{doi}")
        try:
            out += [dict(c, _server=server) for c in json.loads(t).get("collection", [])] if t else []
        except Exception:
            pass
    return out


def pubmed(doi):
    q = urllib.parse.quote(f"{doi}[AID]")
    t = fetch("pubmed_search", doi, f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db=pubmed&retmode=json&term={q}")
    try:
        ids = json.loads(t)["esearchresult"]["idlist"] if t else []
    except Exception:
        ids = []
    if len(ids) != 1:
        return {"pmids": ids, "summary": None}
    t = fetch("pubmed_summary", ids[0], f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?db=pubmed&retmode=json&id={ids[0]}")
    try:
        return {"pmids": ids, "summary": json.loads(t)["result"][ids[0]]}
    except Exception:
        return {"pmids": ids, "summary": None}


def geo(acc):
    soft = fetch("geo_soft", acc, f"https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={acc}&targ=self&form=text&view=brief")
    q = urllib.parse.quote(f"{acc}[ACCN] AND gse[ETYP]")
    t = fetch("gds_search", acc, f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db=gds&retmode=json&term={q}")
    summ = None
    try:
        ids = json.loads(t)["esearchresult"]["idlist"] if t else []
        if ids:
            joined = ",".join(ids[:5])
            s = fetch("gds_summary", acc, f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?db=gds&retmode=json&id={joined}")
            res = json.loads(s)["result"]
            for i in ids[:5]:
                if res.get(i, {}).get("accession") == acc:
                    summ = res[i]
    except Exception:
        summ = None
    return soft, summ


def main():
    collections = load_collections()
    families = [f for f in build_families(collections) if f["in_scope"]]
    dois = sorted({f["doi"] for f in families if f["doi"]})
    gses = sorted({g for f in families for g in f["gse"]}, key=lambda a: int(a[3:]))
    print(f"{utcnow()} in-scope families {len(families)}; DOIs {len(dois)}; GSE {len(gses)}", flush=True)
    extra = 0
    for n, doi in enumerate(dois, 1):
        m = crossref(doi)
        if m:
            for rel in ("has-preprint", "is-preprint-of"):
                for r in (m.get("relation") or {}).get(rel, []):
                    if r.get("id-type") == "doi":
                        crossref(norm_doi(r["id"])); extra += 1
        biorxiv_pubs(doi)
        if doi.startswith("10.1101/"):
            biorxiv_details(doi)
        pubmed(doi)
        if n % 25 == 0:
            print(f"{utcnow()} DOI {n}/{len(dois)}", flush=True)
    for n, acc in enumerate(gses, 1):
        geo(acc)
        if n % 25 == 0:
            print(f"{utcnow()} GEO {n}/{len(gses)}", flush=True)
    # Geneformer citations (protocol section 8)
    with open(DATA / "inputs/geneformer_inventory.csv", newline="", encoding="utf-8") as f:
        cites = sorted({r["Source"] for r in csv.DictReader(f)})
    for n, c in enumerate(cites, 1):
        literal = re.search(r"10\.\d{4,9}/[^\s]+", c)
        if literal:
            doi = norm_doi(literal.group(0).rstrip("."))
            crossref(doi); biorxiv_pubs(doi); biorxiv_details(doi); pubmed(doi)
        elif not c.startswith("Datasets. 10x Genomics"):
            q = urllib.parse.quote(c)
            fetch("crossref_search", c, f"https://api.crossref.org/works?rows=5&query.bibliographic={q}")
        if n % 25 == 0:
            print(f"{utcnow()} citation {n}/{len(cites)}", flush=True)
    print(f"{utcnow()} FETCH PASS COMPLETE (extra relation DOIs {extra})", flush=True)


if __name__ == "__main__":
    main()
