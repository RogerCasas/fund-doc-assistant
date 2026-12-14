"""
Grounded answers: the model may only use the retrieved KID passages, and must cite them.

PLAN
  1. Number the retrieved chunks [1]..[n], each labelled with fund name and page.
  2. Ask the model for JSON: the answer text, the numbers of the passages it used,
     and whether the passages contained the answer at all.
  3. Turn passage numbers into citations (document + page) in code, dropping any
     number that doesn't exist, so a citation can never point at a page we didn't
     retrieve. The model never writes page numbers itself.
  4. If the passages don't contain the answer, say so in the user's language
     instead of letting the model guess (the "not in the documents" eval questions).
"""

from dataclasses import dataclass

from fund_doc_assistant.answer.llm import ChatFn
from fund_doc_assistant.retrieve.bm25 import Hit

LANG_NAME = {"ca": "Catalan", "es": "Spanish", "en": "English"}

SYSTEM = """You answer questions about investment funds using ONLY the numbered \
passages from their key information documents (KIDs) given by the user.
Rules:
- Use only facts stated in the passages. Never use outside knowledge, never guess, \
never compute figures that are not in the passages.
- Answer in {language}, even if the passages are in another language. Quote \
figures exactly as written (percentages, euros, years, SRI x/7).
- List in "sources" the numbers of every passage you used.
- For general questions (what a term means, how something works), explain it with \
what the passages say, e.g. how a KID defines a risk class, and cite them.
- Passage numbers in brackets like [1] are labels, not data: never copy them into \
the answer. Figures written in brackets inside a passage (e.g. "clase de riesgo \
[4]") are the value 4.
- Only if the passages contain nothing relevant, set "found" to false and leave \
"answer" empty.
- Inform, never advise: do not say whether a fund is good, suitable or worth \
buying. Do not predict returns; performance scenarios are not forecasts.
- Be brief: one to four sentences. For comparisons, give each fund's figure."""

SCHEMA: dict[str, object] = {
    "type": "object",
    "properties": {
        "found": {"type": "boolean"},
        "answer": {"type": "string"},
        "sources": {"type": "array", "items": {"type": "integer"}},
    },
    "required": ["found", "answer", "sources"],
}

NOT_FOUND = {
    "ca": "Aquesta informació no apareix als documents de dades fonamentals del corpus.",
    "es": "Esta información no aparece en los documentos de datos fundamentales del corpus.",
    "en": "This information is not in the key information documents of the corpus.",
}


@dataclass(frozen=True)
class Answer:
    text: str
    citations: list[tuple[str, int]]  # (document label, page), in first-use order
    found: bool


# GOAL:   the user message: question + numbered passages.
# HOW:    "[i] <fund name> (<fund_id>, <ISIN>), page p:" followed by the chunk text.
# RESULT: one string; also returns the label per passage number for citations.
def build_context(
    hits: list[Hit], fund_names: dict[str, str]
) -> tuple[str, dict[int, tuple[str, int]]]:
    parts, labels = [], {}
    for i, hit in enumerate(hits, start=1):
        c = hit.chunk
        fund = fund_names.get(str(c["fund_id"]), str(c["fund_id"]))
        label = f"{fund} ({c['isin']})"
        labels[i] = (label, int(str(c["page"])))
        parts.append(f"[{i}] {label}, page {c['page']}:\n{c['text']}")
    return "\n\n".join(parts), labels


# GOAL:   answer one question from retrieved chunks.
# HOW:    one structured LLM call; map passage numbers to (document, page), dedupe,
#         drop unknown numbers; empty or not-found answers become the fixed text.
# RESULT: an Answer; found=False means the corpus doesn't hold the answer.
def answer_question(
    question: str, language: str, hits: list[Hit], fund_names: dict[str, str], chat: ChatFn
) -> Answer:
    if not hits:
        return Answer(NOT_FOUND[language], [], False)
    context, labels = build_context(hits, fund_names)
    system = SYSTEM.format(language=LANG_NAME[language])
    result = chat(system, f"Question: {question}\n\nPassages:\n\n{context}", SCHEMA)
    text = str(result.get("answer", "")).strip()
    if not result.get("found") or not text:
        return Answer(NOT_FOUND[language], [], False)
    citations: list[tuple[str, int]] = []
    for n in result.get("sources", []) or []:  # type: ignore[union-attr]
        if isinstance(n, int) and n in labels and labels[n] not in citations:
            citations.append(labels[n])
    return Answer(text, citations, True)
