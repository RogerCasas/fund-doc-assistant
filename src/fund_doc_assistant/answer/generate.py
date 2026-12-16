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

import re
from dataclasses import dataclass

from fund_doc_assistant.answer.llm import ChatFn
from fund_doc_assistant.retrieve.bm25 import Hit

LANG_NAME = {"ca": "Catalan", "es": "Spanish", "en": "English"}

SYSTEM = """You answer questions about investment funds using ONLY the numbered \
passages from their key information documents (KIDs) given by the user.
Rules:
- Use only facts stated in the passages. Never use outside knowledge, never guess, \
never compute figures that are not in the passages.
- Answer in {language} only, even if the passages are in another language; never \
switch to any other language. Quote \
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
- Be brief: one to four sentences. For comparisons, give each fund's figure.
- Passages starting "Key figures from this KID" hold checked figures for one fund. \
For comparisons, rankings, lists or tables use those first: one short line per \
fund that matches the question, sorted when asked. Ongoing costs are the yearly \
percentage there, not cost totals in euros or the yearly cost impact.
- "answer" is the full reply in sentences, never just a fund or document name.

Example output:
{{"found": true, "answer": "<one to four sentences with the facts and figures>", \
"sources": [2]}}"""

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


# Words after which a bracketed number is a KID figure, not a passage label.
FIGURE_WORDS = r"(?:riesgo|risc|risk|clase|classe|class|indicador|indicator|sri)"
FIGURE_BEFORE = re.compile(rf"\b{FIGURE_WORDS}\s*$", re.IGNORECASE)


# GOAL:   keep passage labels out of the answer text without losing KID figures.
# HOW:    "[n]" directly after a risk/class word ("clase de riesgo [4]") is kept as
#         "n" only if the passages really state that class ("riesgo 4", "class 4");
#         otherwise it was a passage label the model put there (Q26 got
#         "classe de riesgo [6]" for an SRI 4 fund). Any other "[n]" whose n is a
#         passage number is a label → removed (the citations list shows sources).
# RESULT: "Es de 2 años [3]." → "Es de 2 años."; "riesgo [4] en" → "riesgo 4 en"
#         when a passage says "riesgo 4"; "riesgo [6]" with no such passage → "riesgo".
def clean_markers(text: str, n_passages: int, context: str = "") -> str:
    def stated(n: int) -> bool:
        return bool(re.search(rf"\b{FIGURE_WORDS}\W{{1,3}}{n}\b", context, re.IGNORECASE))

    def replace(match: re.Match[str]) -> str:
        n = int(match.group(1))
        if FIGURE_BEFORE.search(text[: match.start()]) and 1 <= n <= 7 and stated(n):
            return str(n)
        return "" if 1 <= n <= n_passages else match.group(1)

    text = re.sub(r"\[(\d+)\]", replace, text)
    text = re.sub(r"\s+([.,;:)])", r"\1", text)  # "años [3]." left "años ." behind
    return re.sub(r"[ \t]{2,}", " ", text).strip()


# GOAL:   spot answers that only name a document ("Vanguard EM (IE00…), page 2").
# HOW:    only answers that mention a document (fund name or ISIN) can be label-only.
#         Remove the labels, fund names, ISINs, page words and numbers; fewer than
#         three words left means the model gave no actual fact. Short real answers
#         without a fund name ("Clase 5.") are never flagged.
# RESULT: True for label-only answers; the caller retries once, then gives up.
def is_label_only(text: str, labels: dict[int, tuple[str, int]]) -> bool:
    rest = text
    for label, _ in labels.values():
        rest = rest.replace(label, " ").replace(label.rsplit(" (", 1)[0], " ")
    rest = re.sub(r"\b[A-Z]{2}[A-Z0-9]{9}\d\b", " ", rest)  # ISINs
    if rest == text:
        return False
    rest = re.sub(r"\b(?:page|página|pàgina|p|\d+)\b", " ", rest, flags=re.I)
    return len(re.findall(r"\w{3,}", rest)) < 3


# Answers must be in Catalan, Spanish or English. A 7B model sometimes switches to
# Chinese on long or conceptual answers (dev Q49, held-out 3 Q320); any CJK, Cyrillic,
# Arabic or Hebrew character marks a wrong-script answer.
WRONG_SCRIPT_RE = re.compile(r"[\u0400-\u04ff\u0590-\u06ff\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")


def wrong_script(text: str) -> bool:
    return bool(WRONG_SCRIPT_RE.search(text))


LANGUAGE_HINT = (
    "\n\nYour previous answer was not in {language}. Answer again, only in {language}, "
    "using only facts from the passages."
)

RETRY_HINT = (
    "\n\nYour previous answer only named a document. Write the actual fact from the "
    "passages (the figure, date or rule) in a full sentence."
)


# GOAL:   answer one question from retrieved chunks.
# HOW:    one structured LLM call (one retry if it only names a document, one if it is
#         in the wrong script); map passage
#         numbers to (document, page), dedupe, drop unknown numbers; empty or
#         not-found answers become the fixed text.
# RESULT: an Answer; found=False means the corpus doesn't hold the answer.
def answer_question(
    question: str, language: str, hits: list[Hit], fund_names: dict[str, str], chat: ChatFn
) -> Answer:
    if not hits:
        return Answer(NOT_FOUND[language], [], False)
    context, labels = build_context(hits, fund_names)
    system = SYSTEM.format(language=LANG_NAME[language])
    user = f"Question: {question}\n\nPassages:\n\n{context}"
    result = chat(system, user, SCHEMA)
    text = clean_markers(str(result.get("answer", "")), len(labels), context)
    if result.get("found") and text and is_label_only(text, labels):
        # One retry: the model sometimes answers with a passage header only.
        result = chat(system, user + RETRY_HINT, SCHEMA)
        text = clean_markers(str(result.get("answer", "")), len(labels), context)
        if is_label_only(text, labels):
            return Answer(NOT_FOUND[language], [], False)
    if text and wrong_script(text):
        # One retry in the right language, then the honest fixed answer.
        result = chat(system, user + LANGUAGE_HINT.format(language=LANG_NAME[language]), SCHEMA)
        text = clean_markers(str(result.get("answer", "")), len(labels), context)
        if wrong_script(text):
            return Answer(NOT_FOUND[language], [], False)
    if not result.get("found") or not text:
        return Answer(NOT_FOUND[language], [], False)
    citations: list[tuple[str, int]] = []
    for n in result.get("sources", []) or []:  # type: ignore[union-attr]
        if isinstance(n, int) and n in labels and labels[n] not in citations:
            citations.append(labels[n])
    return Answer(text, citations, True)
