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


# ----- dense and hybrid (fake embedder, no Ollama needed) -----

from fund_doc_assistant.retrieve.bm25 import Hit  # noqa: E402
from fund_doc_assistant.retrieve.build import build_retriever  # noqa: E402
from fund_doc_assistant.retrieve.dense import DenseIndex, prefixes  # noqa: E402
from fund_doc_assistant.retrieve.hybrid import HybridIndex, rrf  # noqa: E402

VOCAB = ["riesgo", "risk", "costes", "costs", "alpha", "renta", "internacional", "cartesio"]


# GOAL:   a deterministic stand-in for an embedding model.
# HOW:    count vocabulary words; "risk"/"riesgo" share a dimension, as a real
#         multilingual model would place them close together.
# RESULT: a function with the Embedder signature, plus a call log.
def fake_embedder(log: list[int]):
    def embed(texts: list[str]) -> list[list[float]]:
        log.append(len(texts))
        out = []
        for t in texts:
            words = tokenize(t)
            v = [float(sum(w == x for w in words)) for x in VOCAB]
            v[0] += v[1]  # risk ≈ riesgo
            v[2] += v[3]  # costs ≈ costes
            out.append(v[:1] + v[2:3] + v[4:] or [0.0])
        return out

    return embed


# GOAL:   dense search finds the meaning match and caches chunk embeddings.
# HOW:    English "risk" question over Spanish chunks; build twice with one cache file.
# RESULT: an F02 risk chunk first; the second build embeds nothing new.
def test_dense_index_search_and_cache(tmp_path):
    log: list[int] = []
    cache = tmp_path / "emb.json"
    index = DenseIndex(corpus(), fake_embedder(log), cache_path=cache, fund_names=NAMES)
    assert index.newly_embedded == 6
    hit = index.search("risk", top_k=1, fund_ids={"F02"})[0]
    assert hit.chunk["chunk_id"] == "F02-p1-1"
    again = DenseIndex(corpus(), fake_embedder(log), cache_path=cache, fund_names=NAMES)
    assert again.newly_embedded == 0


# GOAL:   model-specific input formats.
# RESULT: Qwen3 gets an instruction, E5 gets query/passage prefixes, bge-m3 none.
def test_prefixes():
    assert prefixes("qwen3-embedding:0.6b")[0].startswith("Instruct:")
    assert prefixes("jeffh/intfloat-multilingual-e5-large") == ("query: ", "passage: ")
    assert prefixes("bge-m3") == ("", "")


# GOAL:   RRF rewards chunks that both rankings like.
# HOW:    A is 1st and 2nd; B is 2nd and absent; C is absent and 1st.
# RESULT: A first.
def test_rrf():
    a, b, c = ({"chunk_id": x} for x in "ABC")
    fused = rrf([[Hit(a, 9), Hit(b, 5)], [Hit(c, 0.9), Hit(a, 0.8)]])
    assert [h.chunk["chunk_id"] for h in fused][0] == "A"
    assert len(fused) == 3


# GOAL:   hybrid works through the router like the single retrievers.
# RESULT: a comparison question returns both named funds.
def test_hybrid_through_router(tmp_path):
    log: list[int] = []
    hybrid = build_retriever("hybrid", corpus(), NAMES, tmp_path, embed=fake_embedder(log))
    assert isinstance(hybrid, HybridIndex)
    hits = search(hybrid, "Costes de Alpha Renta y Alpha Internacional", NAMES, k_per_fund=2)
    assert {hits[0].chunk["fund_id"], hits[1].chunk["fund_id"]} == {"F01", "F02"}
