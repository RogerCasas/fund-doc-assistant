"""
Download the KIDs listed in data/manifest.csv and extract their text per page.

PLAN
  For each fund with a known source:
    1. resolve the KID URL: CNMV funds → parse the register page for the current DFI link;
       manager funds → use the URL in the manifest as is;
    2. download the PDF to data/pdfs/<fund_id>_<isin>.pdf (git-ignored, never committed);
    3. extract text per page to data/pages/<fund_id>_<isin>.json (git-ignored too);
    4. record the SHA-256 and download time in data/pdfs/fetch_log.csv, so a later run
       can tell when a manager files a new KID.
  Run it on your own machine:  python scripts/fetch.py  [--only F01,F07]

Usage of the documents: personal research and evaluation. They stay their issuers'
property and are not redistributed (see data/README.md).
"""

import argparse
import csv
import hashlib
import json
import sys
import time
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

from fund_doc_assistant.ingest.cnmv import find_kid_url
from fund_doc_assistant.ingest.extract import extract_pages
from fund_doc_assistant.ingest.manifest import Fund, load_manifest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
# A plain, honest client name; no personal details in requests.
HEADERS = {
    "User-Agent": "fund-doc-assistant/0.1 (research; +https://github.com/RogerCasas/fund-doc-assistant)"
}


# GOAL:   one polite HTTP GET.
# HOW:    urllib with a timeout and a descriptive User-Agent.
# RESULT: response bytes, or an exception the caller reports per fund.
def http_get(url: str) -> bytes:
    request = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(request, timeout=30) as response:
        return response.read()


# GOAL:   turn a manifest row into a direct PDF URL.
# HOW:    CNMV rows need the register page parsed (links expire); others are direct links.
# RESULT: URL string, or None when the page shows no KID for that ISIN.
def resolve_kid_url(fund: Fund) -> str | None:
    if fund.source == "cnmv":
        html = http_get(fund.source_url).decode("utf-8", errors="replace")
        return find_kid_url(html, fund.isin)
    return fund.source_url or None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--only", help="comma-separated fund_ids, e.g. F01,F07")
    args = parser.parse_args()
    only = set(args.only.split(",")) if args.only else None

    pdf_dir, pages_dir = DATA / "pdfs", DATA / "pages"
    pdf_dir.mkdir(parents=True, exist_ok=True)
    pages_dir.mkdir(parents=True, exist_ok=True)
    log_rows, failures = [], 0

    # GOAL:   process every fetchable fund, continuing past individual failures.
    # HOW:    try/except per fund; 1 s pause between requests to be gentle with the servers.
    # RESULT: PDFs + page JSONs on disk, a log row per fund, and a non-zero exit if any failed.
    for fund in load_manifest(DATA / "manifest.csv"):
        if only and fund.fund_id not in only:
            continue
        if not fund.fetchable:
            print(f"skip  {fund.fund_id} {fund.fund}: no source yet")
            continue
        stem = f"{fund.fund_id}_{fund.isin}"
        try:
            url = resolve_kid_url(fund)
            if not url:
                raise RuntimeError("no KID link found on the source page")
            pdf = http_get(url)
            if not pdf.startswith(b"%PDF"):
                raise RuntimeError("download is not a PDF")
            (pdf_dir / f"{stem}.pdf").write_bytes(pdf)
            pages = extract_pages(pdf_dir / f"{stem}.pdf")
            (pages_dir / f"{stem}.json").write_text(
                json.dumps(
                    {"fund_id": fund.fund_id, "isin": fund.isin, "pages": pages},
                    ensure_ascii=False,
                    indent=1,
                ),
                encoding="utf-8",
            )
            sha = hashlib.sha256(pdf).hexdigest()
            log_rows.append(
                [
                    fund.fund_id,
                    fund.isin,
                    len(pages),
                    sha,
                    datetime.now(UTC).isoformat(timespec="seconds"),
                ]
            )
            print(f"ok    {fund.fund_id} {fund.fund}: {len(pages)} pages")
        except Exception as error:  # report and carry on with the next fund
            failures += 1
            print(f"FAIL  {fund.fund_id} {fund.fund}: {error}", file=sys.stderr)
        time.sleep(1)

    with (pdf_dir / "fetch_log.csv").open("a", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows(log_rows)
    print(f"\n{len(log_rows)} downloaded, {failures} failed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
