"""
Tests for ingestion: manifest loading, CNMV KID-link parsing, per-page PDF extraction.

PLAN
  No network: CNMV pages are small HTML fixtures with the real page structure,
  and the PDF is generated on the fly with fpdf2.
"""

from pathlib import Path

from fpdf import FPDF

from fund_doc_assistant.ingest.cnmv import find_kid_url
from fund_doc_assistant.ingest.extract import extract_pages
from fund_doc_assistant.ingest.manifest import load_manifest

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).parent / "fixtures"


# GOAL:   the manifest stays well-formed as funds are added.
# HOW:    load it and check counts, unique ids/ISINs and that CNMV rows have a page URL.
# RESULT: a typo in the CSV fails CI instead of failing silently at fetch time.
def test_manifest_is_consistent():
    funds = load_manifest(ROOT / "data" / "manifest.csv")
    assert len(funds) == 27
    assert len({f.fund_id for f in funds}) == len(funds)
    assert len({f.isin for f in funds}) == len(funds)
    assert all(len(f.isin) == 12 for f in funds)
    assert all(f.source_url.startswith("https://www.cnmv.es/") for f in funds if f.source == "cnmv")
    assert {f.kid_lang for f in funds} <= {"es", "en", "ca"}


# GOAL:   pick the right class's KID on a multi-class page.
# HOW:    ask for class P's ISIN; class E's link and the prospectus must be ignored.
def test_find_kid_url_matches_isin_on_class_page():
    html = (FIXTURES / "cnmv_classes.html").read_text(encoding="utf-8")
    assert find_kid_url(html, "ES0159259029").endswith("KID_P")


# GOAL:   a class with an empty DFI cell (newly registered) returns None, not a wrong link.
def test_find_kid_url_returns_none_when_class_has_no_kid():
    html = (FIXTURES / "cnmv_classes.html").read_text(encoding="utf-8")
    assert find_kid_url(html, "ES0159259037") is None


# GOAL:   single-class pages have no ISIN column; the one DFI link is the answer.
def test_find_kid_url_single_class_page():
    html = (FIXTURES / "cnmv_single.html").read_text(encoding="utf-8")
    assert find_kid_url(html, "ES0116567035").endswith("KID_SINGLE")


# GOAL:   page numbers in the output match the PDF (they become citations).
# HOW:    build a 2-page PDF with known text, extract, check numbering and content.
def test_extract_pages_keeps_page_numbers(tmp_path):
    pdf = FPDF()
    pdf.set_font("Helvetica", size=12)
    for text in ["Indicador de riesgo: 2", "Costes corrientes: 0,74 %"]:
        pdf.add_page()
        pdf.cell(text=text)
    path = tmp_path / "kid.pdf"
    pdf.output(str(path))

    pages = extract_pages(path)
    assert [p["page"] for p in pages] == [1, 2]
    assert "riesgo" in pages[0]["text"]
    assert "0,74" in pages[1]["text"]
