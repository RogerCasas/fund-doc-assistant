"""
Tests for chunking, BM25 and fund routing, on synthetic KID-like text (no real KIDs).

GOAL / HOW / RESULT per test: each test names the behaviour it protects.
"""

from fund_doc_assistant.ingest.chunk import MAX_CHARS, chunk_pages, detect_section
from fund_doc_assistant.retrieve.bm25 import BM25Index, tokenize
from fund_doc_assistant.retrieve.router import find_funds, search

NAMES = {
    "F01": "Alpha Renta FI",
    "F02": "Alpha Internacional FI",
    "F07": "Cartesio X FI",
    "F08": "Cartesio Y FI",
    "F12": "Vanguard Global Stock Index Fund",
}


def pages(*texts: str) -> list[dict[str, object]]:
    return [{"page": i, "text": t} for i, t in enumerate(texts, start=1)]


# GOAL:   headings are found in Spanish and English, numbered or not, accents or not.
# HOW:    probe typical heading lines and a cost-table line that repeats a heading mid-line.
# RESULT: the right section key, and None for the mid-line repeat.
def test_detect_section_languages_and_numbering():
    assert detect_section("¿Cuáles son los costes?") == "costs"
    assert detect_section("5. ¿Cuales son los costes?") == "costs"
    assert detect_section("What are the risks and what could I get in return?") == "risks"
    assert detect_section("How long should I hold it and can I take money out early?") == "holding"
    assert detect_section("Costes únicos de entrada o salida ¿Cuáles son los costes?") is None


# GOAL:   chunks carry the section of the last heading and never cross a page.
# HOW:    two pages; the second continues the section of the first, then a new heading.
# RESULT: header → product → product (page 2) → costs, with the right page numbers.
def test_chunk_pages_sections_and_pages():
    chunks = chunk_pages(
        "F01",
        "ES000",
        pages(
            "Producto: Alpha\n¿Qué es este producto?\nRenta fija europea.",
            "Sigue el objetivo.\n¿Cuáles son los costes?\nComisión de gestión 1 %.",
        ),
    )
    assert [(c.page, c.section) for c in chunks] == [
        (1, "header"),
        (1, "product"),
        (2, "product"),
        (2, "costs"),
    ]
    assert chunks[0].chunk_id == "F01-p1-1"


# GOAL:   long sections are split, with one line of overlap, and stay under the limit.
# HOW:    one page of 40 lines of 60 characters under a single heading.
# RESULT: several chunks, each at most MAX_CHARS plus one line, consecutive chunks share a line.
def test_chunk_pages_splits_long_sections():
    body = "\n".join(f"line {i:02d} " + "x" * 52 for i in range(40))
    chunks = chunk_pages("F01", "ES000", pages("¿Qué es este producto?\n" + body))
    assert len(chunks) > 2
    assert all(len(c.text) <= MAX_CHARS + 61 for c in chunks)
    assert chunks[0].text.splitlines()[-1] == chunks[1].text.splitlines()[0]


# GOAL:   a KID whose headings are graphics still produces searchable chunks.
# HOW:    two pages with no heading lines.
# RESULT: page 1 is "header", page 2 is "unknown".
def test_chunk_pages_without_headings():
    chunks = chunk_pages("F04", "ES000", pages("Texto sin títulos.", "Más texto."))
    assert [c.section for c in chunks] == ["header", "unknown"]


# GOAL:   tokens compare across accents and keep ISINs whole.
# RESULT: "Comisión" == "comision"; the ISIN is one token; stopwords are gone.
def test_tokenize():
    assert tokenize("La Comisión de gestión del ES0119199000") == [
        "comision",
        "gestion",
        "es0119199000",
    ]


def corpus() -> list[dict[str, object]]:
    rows = [
        ("F01", 1, "risks", "Indicador de riesgo: clase 2 en una escala de 7."),
        ("F01", 2, "costs", "Costes corrientes: comisión de gestión 0,6 %."),
        ("F02", 1, "risks", "Indicador de riesgo: clase 5 en una escala de 7."),
        ("F02", 2, "costs", "Costes corrientes: comisión de gestión 1,5 %."),
        ("F07", 1, "costs", "Costes corrientes 0,9 % y comisión de éxito."),
        ("F08", 1, "costs", "Costes corrientes 1,2 %."),
    ]
    return [
        {"chunk_id": f"{f}-p{p}-1", "fund_id": f, "isin": "X", "page": p, "section": s, "text": t}
        for f, p, s, t in rows
    ]


# GOAL:   a Catalan question finds the Spanish risk chunk (synonym bridge).
# HOW:    "risc" expands to "riesgo"; restrict to F02 with fund_ids.
# RESULT: the F02 risk chunk ranks first.
def test_bm25_cross_language_and_filter():
    index = BM25Index(corpus(), fund_names=NAMES)
    hits = index.search("Quin és el risc?", top_k=2, fund_ids={"F02"})
    assert hits[0].chunk["chunk_id"] == "F02-p1-1"
    assert all(h.chunk["fund_id"] == "F02" for h in hits)


# GOAL:   fund names are detected, including one-letter class names and long names.
# RESULT: X and Y are told apart, order follows the question, generic words don't match.
def test_find_funds():
    assert find_funds("Compara Cartesio Y y Cartesio X", NAMES) == ["F08", "F07"]
    assert find_funds("SRI del Vanguard Global Stock Index?", NAMES) == ["F12"]
    assert find_funds("¿Qué fondos tienen SRI 2?", NAMES) == []


# GOAL:   a comparison returns chunks from every named fund, interleaved.
# RESULT: the first two hits are one from each fund.
def test_routed_search_covers_each_fund():
    index = BM25Index(corpus(), fund_names=NAMES)
    hits = search(index, "Costes de Alpha Renta y Alpha Internacional", NAMES, k_per_fund=2)
    assert {hits[0].chunk["fund_id"], hits[1].chunk["fund_id"]} == {"F01", "F02"}
