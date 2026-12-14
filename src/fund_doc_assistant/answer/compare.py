"""
Comparisons computed in code: the model reads the question, Python does the maths.

PLAN
  A 7B model reads a 24-row table well but sorts and filters it badly (dev Q39 put
  an SRI 5 fund at 3). So for comparison questions the model only translates the
  question into a small query (which figures, which condition, which order), and
  Python filters and sorts the key-figures table and writes the answer lines. The
  figures in the answer then come straight from the checked table, never from
  the model. Questions the query can't express (scenarios, objectives) return
  None and go through the normal passage-based answer.
"""

from dataclasses import dataclass

from fund_doc_assistant.answer.fields import KeyFigures
from fund_doc_assistant.answer.llm import ChatFn

FIELDS = [
    "sri",
    "rhp_years",
    "ongoing_costs_pct",
    "entry_fee",
    "exit_fee",
    "performance_fee",
    "distribution",
]
NUMERIC = {"sri", "rhp_years", "ongoing_costs_pct"}

PARSE_SYSTEM = """You turn a question about investment funds into a query over a \
table of key figures. Columns:
- sri: risk indicator 1-7
- rhp_years: recommended holding period in years
- ongoing_costs_pct: yearly management and other costs, % of the investment
- entry_fee, exit_fee, performance_fee: text, "none" when there is no fee
- distribution: accumulating or distributing (income reinvested or paid out)
Return:
- fields: the columns the question asks about (empty if none of them fits, e.g. \
performance scenarios, objectives, depositary, index);
- min_value / max_value: a numeric bound on the FIRST field if the question sets \
one ("SRI 2 or less" -> max_value 2; "SRI 6 or 7" -> min_value 6), else null;
- no_fee: true if the question asks for funds WITHOUT the fee fields it names;
- order: "asc" or "desc" if the question ranks or asks for the lowest/highest \
(lowest -> asc), else "none";
- top: 1 if it asks for the single lowest/highest fund, else null.
The question may be in Catalan, Spanish or English."""

PARSE_SCHEMA: dict[str, object] = {
    "type": "object",
    "properties": {
        "fields": {"type": "array", "items": {"type": "string", "enum": FIELDS}},
        "min_value": {"type": ["number", "null"]},
        "max_value": {"type": ["number", "null"]},
        "no_fee": {"type": "boolean"},
        "order": {"type": "string", "enum": ["asc", "desc", "none"]},
        "top": {"type": ["integer", "null"]},
    },
    "required": ["fields", "min_value", "max_value", "no_fee", "order", "top"],
}

LABELS = {
    "ca": {
        "sri": "SRI {v}/7",
        "rhp_years": "període recomanat {v} anys",
        "ongoing_costs_pct": "costos corrents {v}% l'any",
        "entry_fee": "comissió d'entrada: {v}",
        "exit_fee": "comissió de sortida: {v}",
        "performance_fee": "comissió d'èxit: {v}",
        "distribution": "rendiments: {v}",
    },
    "es": {
        "sri": "SRI {v}/7",
        "rhp_years": "periodo recomendado {v} años",
        "ongoing_costs_pct": "costes corrientes {v}% al año",
        "entry_fee": "comisión de entrada: {v}",
        "exit_fee": "comisión de salida: {v}",
        "performance_fee": "comisión de éxito: {v}",
        "distribution": "rendimientos: {v}",
    },
    "en": {
        "sri": "SRI {v}/7",
        "rhp_years": "recommended holding period {v} years",
        "ongoing_costs_pct": "ongoing costs {v}% a year",
        "entry_fee": "entry fee: {v}",
        "exit_fee": "exit fee: {v}",
        "performance_fee": "performance fee: {v}",
        "distribution": "income: {v}",
    },
}
# Fee and income words from kid_fields.csv (English) shown in the answer language.
WORDS = {
    "ca": {"none": "cap", "accumulating": "es reinverteixen", "not stated": "no indicat"},
    "es": {"none": "ninguna", "accumulating": "se reinvierten", "not stated": "no indicado"},
    "en": {},
}
INTRO = {
    "ca": "Segons els documents de dades fonamentals:",
    "es": "Según los documentos de datos fundamentales:",
    "en": "According to the key information documents:",
}
NONE_MATCH = {
    "ca": "Cap fons del corpus compleix aquesta condició.",
    "es": "Ningún fondo del corpus cumple esta condición.",
    "en": "No fund in the corpus meets this condition.",
}
NO_KID = {
    "ca": "{name}: no hi ha document de dades fonamentals al corpus.",
    "es": "{name}: no hay documento de datos fundamentales en el corpus.",
    "en": "{name}: no key information document in the corpus.",
}


@dataclass(frozen=True)
class Comparison:
    text: str
    citations: list[tuple[str, int]]


# GOAL:   ask the model which figures, condition and order the question wants.
# HOW:    one structured call; unknown field names are dropped.
# RESULT: the parsed query, or None when no table column fits the question.
def parse_query(question: str, chat: ChatFn) -> dict[str, object] | None:
    query = chat(PARSE_SYSTEM, f"Question: {question}", PARSE_SCHEMA)
    fields = [f for f in query.get("fields", []) or [] if f in FIELDS]  # type: ignore[union-attr]
    if not fields:
        return None
    return {**query, "fields": list(dict.fromkeys(fields))}


def _number(value: str) -> float | None:
    try:
        return float(value)
    except ValueError:
        return None


# GOAL:   filter and sort the chosen funds, then write one line per fund.
# HOW:    bounds apply to the first field if it is numeric; no_fee keeps funds whose
#         named fee fields are all "none"; sorting uses the first numeric field;
#         named funds without a KID get their own line. Citations: each listed
#         fund's KID page with the figures.
# RESULT: a Comparison with the answer text and citations.
def run_query(
    query: dict[str, object],
    fund_ids: list[str],
    missing: list[str],
    figures: dict[str, KeyFigures],
    fund_names: dict[str, str],
    language: str,
) -> Comparison:
    fields = [str(f) for f in query["fields"]]  # type: ignore[union-attr]
    rows = [figures[f] for f in fund_ids if f in figures]
    first = fields[0]
    if first in NUMERIC:
        low, high = query.get("min_value"), query.get("max_value")
        for bound, keep in ((low, lambda v, b: v >= b), (high, lambda v, b: v <= b)):
            if isinstance(bound, int | float):
                rows = [
                    r
                    for r in rows
                    if (v := _number(getattr(r, first))) is not None and keep(v, bound)
                ]
    fee_fields = [f for f in fields if f.endswith("_fee")]
    if query.get("no_fee") and fee_fields:
        rows = [r for r in rows if all(getattr(r, f) == "none" for f in fee_fields)]
    numeric = [f for f in fields if f in NUMERIC]
    order = query.get("order")
    if numeric and order in ("asc", "desc"):
        key = numeric[0]
        rows.sort(key=lambda r: _number(getattr(r, key)) or 0.0, reverse=order == "desc")
        if query.get("top") == 1:
            rows = rows[:1]

    words = WORDS[language]
    lines = []
    for r in rows:
        parts = [
            LABELS[language][f].format(v=words.get(getattr(r, f), getattr(r, f))) for f in fields
        ]
        lines.append(f"- {fund_names.get(r.fund_id, r.fund_id)}: " + "; ".join(parts))
    lines += ["- " + NO_KID[language].format(name=fund_names.get(m, m)) for m in missing]
    if not rows and not missing:
        return Comparison(NONE_MATCH[language], [])
    citations = [(f"{fund_names.get(r.fund_id, r.fund_id)} ({r.isin})", r.page) for r in rows]
    return Comparison(INTRO[language] + "\n" + "\n".join(lines), citations)
