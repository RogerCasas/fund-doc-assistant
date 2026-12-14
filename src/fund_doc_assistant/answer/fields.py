"""
Key figures per KID (SRI, holding period, costs, fees, distribution) for questions
that compare funds or ask across the whole corpus.

PLAN
  Retrieval finds passages, which works for "what is X's SRI?" but not for "which
  bond funds have the lowest costs?": the answer needs one figure from every fund,
  and KID cost tables come out of pypdf with their cells scrambled (the model then
  mixes up "annual cost impact 1.4%" with "ongoing costs 0.30%").
  So the figures live in a small table: SRI and holding period from manifest.csv,
  costs, fees and distribution from data/kid_fields.csv (checked by hand against
  each KID's cost table, read with pypdf's layout mode). For a comparison question,
  each relevant fund gets one short passage built from that table, cited to the
  KID page the figures come from.
"""

import csv
import re
from dataclasses import dataclass
from pathlib import Path

from fund_doc_assistant.ingest.manifest import Fund
from fund_doc_assistant.retrieve.bm25 import Hit
from fund_doc_assistant.retrieve.router import GENERIC, WORD_RE, normalise

# Words that mark a comparison or a corpus-wide question (CA / ES / EN, accents removed).
COMPARISON_RE = re.compile(
    r"\b(compar\w*|taula|tabla|table|rank\w*|ordena\w*|versus|vs|"
    r"tots els fons|todos los fondos|all (the )?funds|del corpus|in the corpus|"
    r"quins fons|que fondos|which funds|"
    r"mes (baix|alt|barat|car)\w*|mas (baj|alt|barat|car)\w*|"
    r"lowest|highest|cheapest|most expensive|longer|shorter|higher|lower)\b"
)

# "Explain what X is" asks for a definition, not a table, even if it mentions "the
# corpus" (held-out2 Q220 got a fee table instead of an explanation).
EXPLAIN_RE = re.compile(
    r"\b(explica\w*|explain\w*|que vol dir|que significa|what does .* mean|define\w*|"
    r"defineix)\b"
)

# Category filters: question words → words in the manifest's category column.
CATEGORY_FILTERS = [
    (
        r"renda fixa|renta fija|bond|fixed income|monetari|money market|obligacions|bonos",
        r"fixed income|bond|money market",
    ),
    (
        r"renda variable|renta variable|equity|equities|accions|acciones|stock",
        r"equity|msci|s&p|nikkei|healthcare",
    ),
    (r"index|indexat|indexado|tracker", r"index|tracker"),
    (r"msci world", r"msci world"),
    (r"emergent|emerging", r"\bem\b|emerging"),
]


@dataclass(frozen=True)
class KeyFigures:
    fund_id: str
    isin: str
    category: str
    sri: str
    rhp_years: str
    ongoing_costs_pct: str
    entry_fee: str
    exit_fee: str
    performance_fee: str
    distribution: str
    page: int


# GOAL:   join the manifest with kid_fields.csv into one record per fund.
# HOW:    funds without a row in kid_fields.csv (no KID yet) are left out.
# RESULT: {fund_id: KeyFigures}.
def load_key_figures(path: Path, funds: list[Fund]) -> dict[str, KeyFigures]:
    if not path.exists():
        return {}
    rows = {r["fund_id"]: r for r in csv.DictReader(path.open(encoding="utf-8"))}
    out = {}
    for f in funds:
        r = rows.get(f.fund_id)
        if r is None:
            continue
        out[f.fund_id] = KeyFigures(
            f.fund_id,
            f.isin,
            f.category,
            f.sri,
            f.rhp_years,
            r["ongoing_costs_pct"],
            r["entry_fee"],
            r["exit_fee"],
            r["performance_fee"],
            r["distribution"],
            int(r["page"]),
        )
    return out


# GOAL:   does this question need figures from several funds?
# HOW:    two or more named funds, or a comparison / corpus-wide word.
# RESULT: True → add the key-figures passages.
def is_comparison(question: str, named: list[str]) -> bool:
    text = normalise(question)
    if len(named) < 2 and EXPLAIN_RE.search(text):
        return False
    return len(named) >= 2 or bool(COMPARISON_RE.search(text))


# GOAL:   pick the funds a comparison is about.
# HOW:    the named funds if there are two or more; otherwise every fund, narrowed by
#         a category word in the question ("renda fixa" → bond and money-market funds)
#         and by a fund family: a first name word shared by two or more funds
#         ("Vanguard", "CaixaBank") keeps only that family (held-out2 Q211).
# RESULT: fund ids in manifest order.
def select_funds(
    question: str,
    named: list[str],
    figures: dict[str, KeyFigures],
    fund_names: dict[str, str] | None = None,
) -> list[str]:
    if len(named) >= 2:
        return [f for f in named if f in figures]
    text = normalise(question)
    chosen = list(figures)
    for asked, category in CATEGORY_FILTERS:
        if re.search(asked, text):
            chosen = [f for f in chosen if re.search(category, figures[f].category, re.I)]
    first = {}
    for f, n in (fund_names or {}).items():
        words = [w for w in WORD_RE.findall(normalise(n)) if w not in GENERIC]
        if words:
            first[f] = words[0]
    families = {w for w in first.values() if list(first.values()).count(w) >= 2}
    asked = [w for w in families if re.search(rf"\b{re.escape(w)}\b", text)]
    if asked and not named:
        chosen = [f for f in chosen if first.get(f) in asked]
    return chosen or list(figures)


# GOAL:   turn a fund's key figures into a passage the answer step can cite.
# HOW:    a synthetic chunk with the same keys as a real one; section "key figures".
# RESULT: a Hit with score 1.0, placed before the retrieved passages.
def figures_hit(k: KeyFigures) -> Hit:
    text = (
        f"Key figures from this KID ({k.category}): risk indicator (SRI) {k.sri} of 7; "
        f"recommended holding period {k.rhp_years} years; ongoing management and other "
        f"administrative or operating costs {k.ongoing_costs_pct}% of the investment per "
        f"year; entry fee: {k.entry_fee}; exit fee: {k.exit_fee}; performance fee: "
        f"{k.performance_fee}; income: {k.distribution}."
    )
    chunk = {
        "chunk_id": f"figures-{k.fund_id}",
        "fund_id": k.fund_id,
        "isin": k.isin,
        "page": k.page,
        "section": "key figures",
        "text": text,
    }
    return Hit(chunk, 1.0)
