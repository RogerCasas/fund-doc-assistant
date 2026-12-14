"""
The full question → answer path, shared by the API, the CLI and the eval.

PLAN
  guardrail (advice? → fixed refusal) → retrieval (fund routing + dense/BM25)
  → comparison / corpus-wide question? the model parses it into a table query and
    code filters and sorts the checked key figures (answer.compare); if no table
    column fits, key-figure passages go to the normal answer step (answer.fields)
  → grounded answer with citations. Configuration comes from environment variables
  so the same code runs on a laptop, in Docker and in tests:
    FDA_DATA_DIR      folder with chunks.jsonl and manifest.csv (default: repo data/)
    FDA_RETRIEVER     dense | bm25 | hybrid (default dense, the M3 winner)
    FDA_EMBED_MODEL   Ollama embedding model (default bge-m3)
    OLLAMA_MODEL      Ollama chat model (default qwen2.5:7b)
"""

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

from fund_doc_assistant.answer.compare import NO_KID, parse_query, run_query
from fund_doc_assistant.answer.fields import (
    KeyFigures,
    figures_hit,
    is_comparison,
    load_key_figures,
    select_funds,
)
from fund_doc_assistant.answer.generate import NOT_FOUND, answer_question
from fund_doc_assistant.answer.guard import REFUSALS, is_advice
from fund_doc_assistant.answer.llm import ChatFn, ollama_chat
from fund_doc_assistant.ingest.chunk import normalise
from fund_doc_assistant.ingest.manifest import load_manifest
from fund_doc_assistant.retrieve.bm25 import Hit
from fund_doc_assistant.retrieve.build import build_retriever
from fund_doc_assistant.retrieve.dense import DEFAULT_MODEL
from fund_doc_assistant.retrieve.hybrid import Retriever
from fund_doc_assistant.retrieve.router import find_funds, search

# Past returns ("return in 2024", "rentabilidad del año pasado") are not in a KID: it
# shows performance *scenarios*, which the model presented as a 2024 return
# (held-out Q119). Such questions get the fixed not-found answer without a model call.
PAST_RETURN_RE = re.compile(
    r"\b(rentabilitat|rentabilidad|rendiment|rendimiento|return|returns|performance)\b"
    r".*\b(19|20)\d\d\b|\b(19|20)\d\d\b.*\b(rentabilitat|rentabilidad|rendiment|"
    r"rendimiento|return|returns)\b|(any passat|ano pasado|last year|historica|historic)"
)

DEFAULT_DATA = Path(__file__).resolve().parents[3] / "data"


@dataclass(frozen=True)
class Result:
    answer: str
    citations: list[tuple[str, int]]
    refused: bool
    found: bool
    retrieved: list[dict[str, object]]  # the chunks shown to the model (for the eval)


class Assistant:
    """Holds the retriever, fund names and chat model; answers questions."""

    def __init__(
        self,
        retriever: Retriever,
        fund_names: dict[str, str],
        chat: ChatFn,
        figures: dict[str, KeyFigures] | None = None,
    ) -> None:
        self.retriever, self.fund_names, self.chat = retriever, fund_names, chat
        self.figures = figures or {}
        # Funds whose KID is in the corpus (the manifest also lists funds still missing).
        self.with_kid = {str(c["fund_id"]) for c in retriever.chunks}
        # Position of every chunk, to find the one that follows a hit (same page).
        self._index = {str(c["chunk_id"]): i for i, c in enumerate(retriever.chunks)}

    # GOAL:   build the assistant from files and environment variables.
    # HOW:    load chunks and manifest, build the retriever, connect the chat model.
    # RESULT: an Assistant, or FileNotFoundError if the corpus wasn't built yet.
    @classmethod
    def from_env(cls) -> "Assistant":
        data = Path(os.environ.get("FDA_DATA_DIR", DEFAULT_DATA))
        path = data / "chunks.jsonl"
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found: run scripts/fetch.py and scripts/build_chunks.py first."
            )
        chunks = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        funds = load_manifest(data / "manifest.csv")
        names = {f.fund_id: f.fund for f in funds}
        retriever = build_retriever(
            os.environ.get("FDA_RETRIEVER", "dense"),
            chunks,
            names,
            data,
            model=os.environ.get("FDA_EMBED_MODEL", DEFAULT_MODEL),
        )
        figures = load_key_figures(data / "kid_fields.csv", funds)
        return cls(retriever, names, ollama_chat(), figures)

    # GOAL:   don't lose a fact that sits just after the chunk that was found.
    # HOW:    chunks are cut every ~900 characters, so a heading ("Indicador de riesgo")
    #         and its figure ("clase de riesgo [4]") can land in consecutive chunks. For
    #         each hit, add the next chunk of the same page right after it (no duplicates).
    # RESULT: at most twice as many passages, in reading order around each hit.
    def with_neighbours(self, hits: list[Hit]) -> list[Hit]:
        chunks = self.retriever.chunks
        out: list[Hit] = []
        seen: set[str] = set()
        for hit in hits:
            group = [hit]
            i = self._index.get(str(hit.chunk["chunk_id"]))
            if i is not None and i + 1 < len(chunks):
                nxt = chunks[i + 1]
                same_page = (nxt["fund_id"], nxt["page"]) == (
                    hit.chunk["fund_id"],
                    hit.chunk["page"],
                )
                if same_page:
                    group.append(Hit(nxt, hit.score))
            for h in group:
                cid = str(h.chunk["chunk_id"])
                if cid not in seen:
                    seen.add(cid)
                    out.append(h)
        return out

    # GOAL:   answer one question end to end.
    # HOW:    1) advice → fixed refusal; past return or only funds with no KID →
    #         fixed not-found (no retrieval);
    #         2) comparison the table can answer → computed in code (answer.compare);
    #         3) retrieve 5 chunks per named fund (8 when none is named; 3 for other
    #         comparisons, where corpus-wide retrieval mostly adds noise), plus the
    #         chunk that follows each hit;
    #         4) key-figures passages first: every relevant fund for a comparison,
    #         else up to 4 funds in play (named or retrieved);
    #         5) grounded answer with citations.
    # RESULT: a Result with everything the API and the eval need.
    def ask(self, question: str, language: str) -> Result:
        advice, _reason = is_advice(question, self.chat)
        if advice:
            return Result(REFUSALS[language], [], True, True, [])
        if PAST_RETURN_RE.search(normalise(question)):
            return Result(NOT_FOUND[language], [], False, False, [])
        named = find_funds(question, self.fund_names)
        # Every named fund lacks a KID: say so, instead of letting retrieval fall back
        # to a look-alike fund (held-out2 Q217/Q219 gave Vanguard's figures for
        # Fidelity S&P 500 and Amundi EM; dev Q10).
        if named and not any(f in self.with_kid for f in named):
            lines = [NO_KID[language].format(name=self.fund_names.get(f, f)) for f in named]
            return Result(" ".join(lines), [], False, False, [])
        compare = bool(self.figures) and is_comparison(question, named)
        if compare and (query := parse_query(question, self.chat)):
            chosen = select_funds(question, named, self.figures, self.fund_names)
            missing = [f for f in named if f not in self.figures]
            table = run_query(query, chosen, missing, self.figures, self.fund_names, language)
            return Result(table.text, table.citations, False, True, [])
        k = 5 if named else (3 if compare else 8)
        hits = self.with_neighbours(search(self.retriever, question, self.fund_names, k_per_fund=k))
        if compare:
            funds = select_funds(question, named, self.figures, self.fund_names)
        else:
            # Single-fund questions also get the checked key figures of the funds in
            # play (named or retrieved, at most 4): the income policy or a fee can sit
            # in a passage the retriever missed (dev Q30), and a misread sentence
            # ("no es de distribución", Q49) is contradicted by the table line.
            seen = dict.fromkeys(named + [str(h.chunk["fund_id"]) for h in hits])
            funds = [f for f in seen if f in self.figures][:4]
        hits = [figures_hit(self.figures[f]) for f in funds] + hits
        answer = answer_question(question, language, hits, self.fund_names, self.chat)
        return Result(answer.text, answer.citations, False, answer.found, [h.chunk for h in hits])
