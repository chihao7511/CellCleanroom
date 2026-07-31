"""Probe public GEO supplementary download availability without fetching matrices."""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any

import requests


GEO_PAGE = "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi"
GEO_DOWNLOAD = "https://www.ncbi.nlm.nih.gov/geo/download/"


def probe_geo_accession(accession: str) -> dict[str, Any]:
    """Return lightweight GEO page and family-download metadata."""

    accession = accession.strip().upper()
    page = requests.get(GEO_PAGE, params={"acc": accession}, timeout=60)
    page.raise_for_status()
    page_text = page.text

    download = _probe_family_download(accession)

    return {
        "accession": accession,
        "title": _extract_title(page_text),
        "bioproject": _extract_first(r"BioProject</td>\s*<td[^>]*>\s*<a[^>]*>([^<]+)", page_text),
        "sra": _extract_first(r"SRA</td>\s*<td[^>]*>\s*<a[^>]*>([^<]+)", page_text),
        "supplementary_files": "; ".join(_extract_supplementary_files(page_text)),
        "download_status": download.get("status", ""),
        "download_content_length": download.get("content_length", ""),
        "download_content_type": download.get("content_type", ""),
        "download_url": download.get("url", ""),
        "download_error": download.get("error", ""),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("accessions", nargs="+")
    parser.add_argument("--out-dir", default="outputs/geo_file_probe")
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for accession in args.accessions:
        try:
            records.append(probe_geo_accession(accession))
        except requests.RequestException as error:
            records.append({
                "accession": accession.strip().upper(),
                "title": "",
                "bioproject": "",
                "sra": "",
                "supplementary_files": "",
                "download_status": "",
                "download_content_length": "",
                "download_content_type": "",
                "download_url": "",
                "download_error": str(error),
            })

    csv_path = out_dir / "geo_file_probe.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    (out_dir / "geo_file_probe.json").write_text(
        json.dumps(records, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(f"Wrote GEO file probe for {len(records)} accessions to {csv_path}")
    return 0


def _extract_title(text: str) -> str:
    title = _extract_first(r"<td[^>]*>Title</td>\s*<td[^>]*>(.*?)</td>", text)
    return _strip_html(title)


def _probe_family_download(accession: str) -> dict[str, str]:
    response = requests.head(
        GEO_DOWNLOAD,
        params={"acc": accession, "format": "file"},
        allow_redirects=True,
        timeout=60,
    )
    if response.status_code >= 400 or not response.headers.get("content-length"):
        response = requests.get(
            GEO_DOWNLOAD,
            params={"acc": accession, "format": "file"},
            headers={"Range": "bytes=0-0"},
            stream=True,
            allow_redirects=True,
            timeout=60,
        )
    result = {
        "status": str(response.status_code),
        "content_length": response.headers.get("content-length", ""),
        "content_type": response.headers.get("content-type", ""),
        "url": response.url,
        "error": "",
    }
    if response.status_code >= 400:
        result["error"] = f"HTTP {response.status_code}"
    return result


def _extract_supplementary_files(text: str) -> list[str]:
    files = []
    for match in re.finditer(r"(GSE\d+_[^<>\s]+)\s*</a>.*?(\d+(?:\.\d+)?)\s*([KMG]b)", text, re.I | re.S):
        files.append(f"{match.group(1)} {match.group(2)} {match.group(3)}")
    return files


def _extract_first(pattern: str, text: str) -> str:
    match = re.search(pattern, text, re.I | re.S)
    return _strip_html(match.group(1)) if match else ""


def _strip_html(value: str) -> str:
    value = re.sub(r"<[^>]+>", " ", value or "")
    return " ".join(value.split())


if __name__ == "__main__":
    raise SystemExit(main())
