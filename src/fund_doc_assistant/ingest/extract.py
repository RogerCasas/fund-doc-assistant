"""
Extract text from a KID PDF, one record per page.

PLAN
  Page numbers are what the assistant cites, so we keep text per page rather than
  per document: [{"page": 1, "text": "..."}, ...]. pypdf is pure Python (no system
  packages), which keeps the Docker image and CI simple. Tables (costs, scenarios)
  may come out in a jumbled order; we keep the raw text now and handle tables with a
  structured extraction step later in M3.
"""

from pathlib import Path

from pypdf import PdfReader


# GOAL:   per-page text with 1-based page numbers (as printed and as cited).
# HOW:    PdfReader → page.extract_text(); collapse runs of blank lines.
# RESULT: list of {"page": n, "text": str}; empty pages are kept so numbering never shifts.
def extract_pages(pdf_path: Path) -> list[dict[str, object]]:
    reader = PdfReader(pdf_path)
    pages = []
    for number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        lines = [line.rstrip() for line in text.splitlines()]
        cleaned = "\n".join(line for line in lines if line.strip())
        pages.append({"page": number, "text": cleaned})
    return pages
