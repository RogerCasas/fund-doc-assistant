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

import re
from dataclasses import dataclass

from fund_doc_assistant.answer.fields import KeyFigures
from fund_doc_assistant.answer.llm import ChatFn
from fund_doc_assistant.ingest.chunk import normalise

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

# A field is kept only if the question names it (CA / ES / EN, accents removed): the
# model once read "escenario favorable a 5 años" as the holding period (dev Q40).
FIELD_WORDS = {
    "sri": r"sri|risc|riesgo|risk",
    "rhp_years": r"periode|periodo|period|manteniment|mantenimiento|holding",
    "ongoing_costs_pct": r"cost|despes|gasto|ongoing|comissio de gestio|management fee",
    "entry_fee": r"entrada|entry|subscripcio|suscripcion",
    "exit_fee": r"sortida|salida|(?<!d')(?<!d’)(?<!d )\bexit\b|reemborsament|reembolso",
    "performance_fee": r"d'exit|d’exit|d exit|exito|success|resultados|rendimiento|performance",
    "distribution": r"dividend|repart|reinvert|reinvest|acumul|accumul|distribu",
}
# Bounds, order and "only the top one" are read from the words, not trusted to the
# model: it set top=1 on "make a table" questions and flipped "2 or less" (Q11, Q15).
MAX_RE = re.compile(r"(\d+(?:[.,]\d+)?)\s*(?:o menys|o menos|or less|or lower|or below)")
MIN_RE = re.compile(r"(\d+(?:[.,]\d+)?)\s*(?:o mes|o mas|or more|or higher|or above|o (?:\d+))")
DESC_RE = re.compile(
    r"highest|most|higher|longer|more risk|mes risc|mas riesgo|mes alt|mas alt|mes llarg|"
    r"mas larg|mayor|major|desc"
)
ASC_RE = re.compile(
    r"lowest|cheapest|lower|least|shorter|mes baix|mas baj|menor|mes barat|mas barat|"
    r"mes curt|mas cort"
)
# "SRI 5", "SRI de 5", "risc 5", "risk class 5": an exact value when no bound is given.
EQUAL_RE = re.compile(
    r"\b(?:sri|risc|riesgo|risk)\b\D{0,20}?\b([1-7])\b(?!\s*(?:/|de|of|sobre)\s*7)"
)
TABLE_RE = re.compile(r"taula|tabla|table|compar|rank|ordena|list|llista|lista")
# "Which funds charge a success fee?": keep funds whose fee is not "none" (held-out2
# Q213 listed every fund). A negation ("don't charge", "no cobren") is the opposite
# case, already handled by the model's no_fee flag.
CHARGES_RE = re.compile(r"\b(cobren|cobra|cobran|charge|charges|tenen|tienen|have)\b")
NEGATION_RE = re.compile(r"\b(no|not|don't|doesn't|ni|sin|sense|without)\b")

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
    text = normalise(question)
    fields = [
        f
        for f in dict.fromkeys(query.get("fields", []) or [])  # type: ignore[arg-type]
        if f in FIELDS and re.search(FIELD_WORDS[f], text)
    ]
    if not fields and query.get("fields"):
        # The model wanted a table but picked the wrong column ("comissió d'èxit" read
        # as an exit fee); when the question's words name exactly one column, use it.
        named = [f for f in FIELDS if re.search(FIELD_WORDS[f], text)]
        fields = named if len(named) == 1 else []
    if not fields:
        return None
    guarded = guards(text, query)
    if any(f.endswith("_fee") for f in fields) and CHARGES_RE.search(text):
        guarded["has_fee"] = not NEGATION_RE.search(text)
    if fields[0] != "sri" and EQUAL_RE.search(text) and guarded["min_value"] is not None:
        if guarded["min_value"] == guarded["max_value"]:  # "SRI 5" bounds the SRI only
            guarded |= {"min_value": None, "max_value": None}
    return {**query, "fields": fields, **guarded}


# GOAL:   take bounds, order and top-1 from the question's own words.
# HOW:    "2 or less" → max 2; "6 or 7" / "3 or more" → min; "SRI 5" with no bound →
#         min = max = 5 (held-out Q114 listed every fund); ranking words set the
#         order (else the model's); top-1 only for a superlative that is not a
#         table, list or comparison request.
# RESULT: the overriding query keys.
def guards(text: str, query: dict[str, object]) -> dict[str, object]:
    high, low = MAX_RE.search(text), MIN_RE.search(text)
    equal = None if (high or low) else EQUAL_RE.search(text)
    order = query.get("order") if query.get("order") in ("asc", "desc") else "none"
    if DESC_RE.search(text):
        order = "desc"
    elif ASC_RE.search(text):
        order = "asc"
    top = 1 if order != "none" and not TABLE_RE.search(text) and not (high or low) else None
    if equal:
        value = float(equal.group(1))
        return {"max_value": value, "min_value": value, "order": order, "top": None}
    return {
        "max_value": float(high.group(1).replace(",", ".")) if high else None,
        "min_value": float(low.group(1).replace(",", ".")) if low else None,
        "order": order,
        "top": top,
    }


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
    if query.get("has_fee") is True and fee_fields:
        rows = [r for r in rows if any(getattr(r, f) != "none" for f in fee_fields)]
    elif (query.get("no_fee") or query.get("has_fee") is False) and fee_fields:
        rows = [r for r in rows if all(getattr(r, f) == "none" for f in fee_fields)]
    numeric = [f for f in fields if f in NUMERIC]
    order = query.get("order")
    if numeric and order in ("asc", "desc"):
        key = numeric[0]
        rows.sort(key=lambda r: _number(getattr(r, key)) or 0.0, reverse=order == "desc")
        # "Which has the lowest…": the whole sorted list is clearer for a few funds (the
        # reader sees by how much); across many funds, the top three are enough.
        if query.get("top") == 1 and len(rows) > 5:
            rows = rows[:3]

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
