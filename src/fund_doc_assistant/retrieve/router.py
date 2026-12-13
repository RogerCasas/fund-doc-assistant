"""
Route a question to the funds it names before ranking chunks.

PLAN
  Most eval questions name one or more funds. Plain BM25 over the whole corpus lets a
  long, generic KID (lots of "costs" words) outrank the fund the user asked about, and
  in comparisons it returns chunks from only one of the funds. So: detect the fund
  names in the question, then search inside each named fund separately and merge
  the results. Questions that name no fund ("which funds have SRI 2?") search the
  whole corpus.
"""

import re

from fund_doc_assistant.ingest.chunk import normalise
from fund_doc_assistant.retrieve.bm25 import Hit
from fund_doc_assistant.retrieve.hybrid import Retriever

# Words that appear in many fund names and don't identify one.
GENERIC = {"fund", "fi", "index", "ie", "fondo", "fons", "the", "de", "u", "s"}
WORD_RE = re.compile(r"[a-z0-9]+")


# GOAL:   the identifying words of a fund name.
# HOW:    normalise, split into words (single letters kept: "Cartesio X" vs "Cartesio Y"),
#         drop GENERIC words.
# RESULT: a set such as {"cartesio", "x"} or {"vanguard", "global", "stock"}.
def name_key(name: str) -> set[str]:
    return {w for w in WORD_RE.findall(normalise(name)) if w not in GENERIC}


# GOAL:   which funds does the question name?
# HOW:    a fund is named when all of its identifying words occur in the question.
#         A name that is a subset of another matched name is dropped, so "Vanguard
#         Global Stock" doesn't also count as a shorter name it contains.
# RESULT: fund ids in order of first mention.
def find_funds(question: str, fund_names: dict[str, str]) -> list[str]:
    words = WORD_RE.findall(normalise(question))
    present = set(words)
    matched = {fid: name_key(n) for fid, n in fund_names.items() if name_key(n) <= present}
    keep = [
        fid
        for fid, key in matched.items()
        if not any(key < other for o, other in matched.items() if o != fid)
    ]

    def first_mention(fid: str) -> int:
        return max(words.index(w) for w in matched[fid])  # where the name is complete

    return sorted(keep, key=first_mention)


# GOAL:   the retrieval entry point used by the API and the eval.
# HOW:    named funds → top k_per_fund inside each, merged round-robin so every fund
#         is represented near the top; no named fund → a corpus-wide search.
#         Works with any retriever (BM25, dense or hybrid).
# RESULT: list of Hit, best first.
def search(
    index: Retriever, question: str, fund_names: dict[str, str], k_per_fund: int = 5
) -> list[Hit]:
    funds = [
        f for f in find_funds(question, fund_names) if any(c["fund_id"] == f for c in index.chunks)
    ]
    if not funds:
        return index.search(question, top_k=k_per_fund)
    per_fund = [index.search(question, top_k=k_per_fund, fund_ids={f}) for f in funds]
    merged: list[Hit] = []
    for rank in range(k_per_fund):
        merged.extend(hits[rank] for hits in per_fund if rank < len(hits))
    return merged
