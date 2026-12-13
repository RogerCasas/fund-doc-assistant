"""
Split per-page KID text into small, citable chunks.

PLAN
  Every PRIIPs KID uses the same fixed section questions ("What is this product?",
  "¿Cuáles son los costes?", ...). We tag each chunk with the section it falls under,
  so retrieval can favour the right part of a document (costs vs risk vs holding
  period). Two things found in the real corpus shape the design:
    - pypdf returns two-column layouts out of reading order, so a heading can come
      after the text it introduces. Section tags are therefore a hint, never a filter.
    - some issuers (Bestinver) draw headings as graphics, so no heading is found at
      all. Those chunks get section "unknown" and are still searchable.
  Chunks never cross a page boundary: the page number is what the answer cites.
"""

import re
import unicodedata
from dataclasses import asdict, dataclass

# GOAL:   recognise the seven standard KID sections in Spanish and English.
# HOW:    one regex per section, matched against the start of a line (after an optional
#         "3." numbering), on accent-stripped lowercase text. Only line starts count, so
#         the Vanguard cost tables that repeat "¿Cuáles son los costes?" mid-line don't
#         open a new section.
# RESULT: SECTION_PATTERNS maps a section key to its compiled pattern.
SECTION_PATTERNS: dict[str, re.Pattern[str]] = {
    key: re.compile(rf"^(?:\d+\.\s*)?(?:{pattern})")
    for key, pattern in {
        "purpose": r"finalidad\b|purpose\b",
        "product": r"¿?que es este producto|what is this product",
        "risks": r"¿?que riesgos corro|what are the risks",
        "default": r"¿?que pasa si |what happens if ",
        "costs": r"¿?cuales son los costes|what are the costs",
        "holding": r"¿?cuanto tiempo debo mantener|how long should i hold",
        "complaints": r"¿?como puedo reclamar|how can i complain",
        "other": r"otros datos de interes|other relevant information",
    }.items()
}

MAX_CHARS = 900  # about 200-250 tokens: small enough to cite precisely
OVERLAP_LINES = 1  # repeat the last line of a chunk at the start of the next one


@dataclass(frozen=True)
class Chunk:
    chunk_id: str  # "<fund_id>-p<page>-<n>", stable across runs
    fund_id: str
    isin: str
    page: int
    section: str
    text: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


# GOAL:   compare text without accents or case ("Cuáles" == "cuales").
# HOW:    NFKD decomposition, drop combining marks, lowercase.
# RESULT: a normalised copy used only for matching; chunk text keeps its accents.
def normalise(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(c for c in decomposed if not unicodedata.combining(c)).lower()


# GOAL:   which section, if any, does this line open?
# HOW:    try each pattern on the normalised, stripped line.
# RESULT: the section key, or None for ordinary lines.
def detect_section(line: str) -> str | None:
    probe = normalise(line.strip())
    for key, pattern in SECTION_PATTERNS.items():
        if pattern.match(probe):
            return key
    return None


# GOAL:   turn one fund's pages into chunks.
# HOW:    walk the lines of each page; a heading line closes the current chunk and
#         switches the section; a chunk also closes when it passes MAX_CHARS, carrying
#         the last line over so a sentence cut at the boundary is found in both. The
#         section carries over from one page to the next until a new heading appears;
#         text before the first heading of the document is "header".
# RESULT: list of Chunk, in page order, never spanning two pages.
def chunk_pages(fund_id: str, isin: str, pages: list[dict[str, object]]) -> list[Chunk]:
    chunks: list[Chunk] = []
    section = "header"
    seen_heading = False

    for record in pages:
        page = int(str(record["page"]))
        buffer: list[str] = []
        carried = 0  # lines at the start of buffer repeated from the previous chunk

        def emit(lines: list[str], page: int, section: str) -> None:
            text = "\n".join(lines).strip()
            if text:
                n = sum(1 for c in chunks if c.page == page) + 1
                chunks.append(Chunk(f"{fund_id}-p{page}-{n}", fund_id, isin, page, section, text))

        for line in str(record["text"]).splitlines():
            heading = detect_section(line)
            if heading:
                if len(buffer) > carried:
                    emit(buffer, page, section)
                buffer, carried = [], 0
                section, seen_heading = heading, True
            elif not seen_heading and page > 1 and section == "header":
                # No heading found on page 1 (headings drawn as graphics): stop calling
                # later pages "header".
                section = "unknown"
            buffer.append(line)
            if sum(len(x) + 1 for x in buffer) > MAX_CHARS:
                emit(buffer, page, section)
                buffer = buffer[-OVERLAP_LINES:]
                carried = len(buffer)
        if len(buffer) > carried:
            emit(buffer, page, section)

    return chunks
