"""
Tests for the guardrail, grounded answers and the /ask wiring, with a fake LLM.

GOAL / HOW / RESULT per test: each test names the behaviour it protects.
"""

from fastapi.testclient import TestClient

import fund_doc_assistant.main as main
from fund_doc_assistant.answer.generate import NOT_FOUND, answer_question, build_context
from fund_doc_assistant.answer.guard import REFUSALS
from fund_doc_assistant.answer.pipeline import Assistant
from fund_doc_assistant.main import app
from fund_doc_assistant.retrieve.bm25 import BM25Index, Hit

NAMES = {"F01": "Alpha Renta FI", "F02": "Alpha Internacional FI"}
CHUNKS = [
    {
        "chunk_id": "F01-p2-1",
        "fund_id": "F01",
        "isin": "ES0000000001",
        "page": 2,
        "section": "risks",
        "text": "Indicador de riesgo: clase 2 en una escala de 7.",
    },
    {
        "chunk_id": "F02-p2-1",
        "fund_id": "F02",
        "isin": "ES0000000002",
        "page": 2,
        "section": "risks",
        "text": "Indicador de riesgo: clase 5 en una escala de 7.",
    },
]


# GOAL:   a scripted stand-in for the local model.
# HOW:    answer the guard schema (has "advice") from a flag, the answer schema from a
#         canned dict; record every call.
# RESULT: a ChatFn with a .calls list.
def fake_chat(advice: bool = False, answer: dict | None = None):
    calls = []

    def chat(system, user, schema):
        calls.append((system, user))
        if "advice" in schema["properties"]:
            return {"advice": advice, "reason": "test"}
        return answer or {"found": True, "answer": "SRI 2/7.", "sources": [1]}

    chat.calls = calls
    return chat


def hits() -> list[Hit]:
    return [Hit(c, 1.0) for c in CHUNKS]


# GOAL:   passages are numbered and labelled with fund, ISIN and page.
# RESULT: "[1] Alpha Renta FI (ES0000000001), page 2:" and the matching label map.
def test_build_context_labels():
    text, labels = build_context(hits(), NAMES)
    assert text.startswith("[1] Alpha Renta FI (ES0000000001), page 2:")
    assert labels[2] == ("Alpha Internacional FI (ES0000000002)", 2)


# GOAL:   citations come from passage numbers, invented numbers are dropped, no duplicates.
# RESULT: sources [2, 9, 2] → one citation for passage 2.
def test_answer_citations_are_checked():
    chat = fake_chat(answer={"found": True, "answer": "Clase 5.", "sources": [2, 9, 2]})
    result = answer_question("SRI?", "es", hits(), NAMES, chat)
    assert result.citations == [("Alpha Internacional FI (ES0000000002)", 2)]


# GOAL:   "not in the documents" is a fixed text in the user's language, with no citations.
# RESULT: found=False → NOT_FOUND["ca"]; no hits → no model call at all.
def test_not_found_is_fixed_text():
    chat = fake_chat(answer={"found": False, "answer": "", "sources": []})
    result = answer_question("Rendibilitat?", "ca", hits(), NAMES, chat)
    assert (result.text, result.citations, result.found) == (NOT_FOUND["ca"], [], False)
    empty = fake_chat()
    assert answer_question("x?", "en", [], NAMES, empty).text == NOT_FOUND["en"]
    assert empty.calls == []


# GOAL:   advice questions get the fixed refusal and skip retrieval and answering.
# RESULT: refused=True, Spanish refusal text, exactly one model call (the guard).
def test_pipeline_refuses_advice():
    chat = fake_chat(advice=True)
    assistant = Assistant(BM25Index(CHUNKS, fund_names=NAMES), NAMES, chat)
    result = assistant.ask("¿Me conviene comprar Alpha Renta?", "es")
    assert result.refused and result.answer == REFUSALS["es"]
    assert len(chat.calls) == 1


# GOAL:   factual questions go guard → retrieval (routed) → answer.
# RESULT: two model calls; the answer prompt contains only the named fund's passage.
def test_pipeline_answers_with_routing():
    chat = fake_chat()
    assistant = Assistant(BM25Index(CHUNKS, fund_names=NAMES), NAMES, chat)
    result = assistant.ask("Quin és el risc de Alpha Renta?", "ca")
    assert not result.refused and result.found
    assert result.citations == [("Alpha Renta FI (ES0000000001)", 2)]
    assert len(chat.calls) == 2 and "ES0000000002" not in chat.calls[1][1]
    assert "Catalan" in chat.calls[1][0]


# GOAL:   the API returns the pipeline's result in the agreed shape.
# HOW:    put an assistant with the fake model in place of the lazily built one.
# RESULT: 200 with answer, citations (document + page) and refused.
def test_api_ask_uses_pipeline(monkeypatch):
    assistant = Assistant(BM25Index(CHUNKS, fund_names=NAMES), NAMES, fake_chat())
    monkeypatch.setattr(main, "_assistant", assistant)
    body = (
        TestClient(app)
        .post("/ask", json={"question": "Risc de Alpha Renta?", "language": "ca"})
        .json()
    )
    assert body == {
        "answer": "SRI 2/7.",
        "citations": [{"document": "Alpha Renta FI (ES0000000001)", "page": 2}],
        "refused": False,
    }


# GOAL:   the chunk after a hit (same page) is added, so a split fact isn't lost.
# HOW:    two chunks on one page; the question matches only the first.
# RESULT: both are passed to the model, the hit first; a chunk on another page isn't.
def test_pipeline_adds_next_chunk_on_same_page():
    chunks = [
        {
            "chunk_id": "F01-p2-1",
            "fund_id": "F01",
            "isin": "ES0000000001",
            "page": 2,
            "section": "risks",
            "text": "Indicador de riesgo de Alpha Renta.",
        },
        {
            "chunk_id": "F01-p2-2",
            "fund_id": "F01",
            "isin": "ES0000000001",
            "page": 2,
            "section": "risks",
            "text": "Clase [4] en una escala de 7.",
        },
        {
            "chunk_id": "F01-p3-1",
            "fund_id": "F01",
            "isin": "ES0000000001",
            "page": 3,
            "section": "costs",
            "text": "Costes corrientes 1 %.",
        },
    ]
    assistant = Assistant(BM25Index(chunks, fund_names=NAMES), NAMES, fake_chat())
    result = assistant.ask("Indicador de riesgo de Alpha Renta", "es")
    ids = [c["chunk_id"] for c in result.retrieved]
    assert ids[:2] == ["F01-p2-1", "F01-p2-2"]
    assert ids.count("F01-p2-2") == 1


# GOAL:   passage labels leave the text, bracketed KID figures stay as numbers.
# RESULT: trailing cited labels removed; "[4]" mid-sentence becomes "4".
def test_clean_markers():
    from fund_doc_assistant.answer.generate import clean_markers

    assert clean_markers("Es de 2 años [3]. Sin comisión [1][2].", 8) == (
        "Es de 2 años. Sin comisión."
    )
    context = "[2] Alpha: Hemos clasificado este producto en la clase de riesgo 4."
    assert clean_markers("Clase de riesgo [4] en una escala de 7 [2].", 8, context) == (
        "Clase de riesgo 4 en una escala de 7."
    )
    # Q26 rerun: a label right after "riesgo" whose class no passage states is dropped.
    assert clean_markers("Replica el MSCI World (classe de riesgo [6]).", 8, context) == (
        "Replica el MSCI World (classe de riesgo)."
    )
    # Q26: a passage label after a sentence must not become an SRI figure.
    assert clean_markers("Té una classe de risc 4 [6].", 8) == "Té una classe de risc 4."


# GOAL:   an answer that only names a passage is caught; a real fact is not.
# RESULT: label-only → True; a sentence with a figure → False.
def test_is_label_only():
    from fund_doc_assistant.answer.generate import is_label_only

    labels = {1: ("Alpha Renta FI (ES0000000001)", 2)}
    assert is_label_only("Alpha Renta FI (ES0000000001), page 2", labels)
    assert not is_label_only("El periodo de mantenimiento recomendado es de 5 años.", labels)


# GOAL:   a label-only answer triggers one retry with a hint; the retry's fact is used.
# RESULT: two chat calls; the final answer is the retried text.
def test_label_only_answer_is_retried():
    replies = iter(
        [
            {"found": True, "answer": "Alpha Renta FI (ES0000000001), page 2", "sources": [1]},
            {"found": True, "answer": "El indicador de riesgo es 2.", "sources": [1]},
        ]
    )
    calls = []

    def chat(system, user, schema):
        calls.append(user)
        return next(replies)

    a = answer_question("¿SRI?", "es", hits(), NAMES, chat)
    assert len(calls) == 2 and "only named a document" in calls[1]
    assert a.found and a.text == "El indicador de riesgo es 2."


# GOAL:   comparison questions are detected; plain fact questions are not.
# RESULT: two named funds or a comparison word → True; one-fund fact → False.
def test_is_comparison():
    from fund_doc_assistant.answer.fields import is_comparison

    assert is_comparison("Compara Alpha Renta i Alpha Internacional", ["F01", "F02"])
    assert is_comparison("Quins fons del corpus no cobren comissió d'entrada?", [])
    assert is_comparison("Which has the lowest ongoing costs?", [])
    assert not is_comparison("Quin és el risc de Alpha Renta?", ["F01"])


# GOAL:   the real manifest and kid_fields.csv join for every fetched KID, and a
#         category word narrows a corpus-wide question.
# RESULT: 24 funds with figures; "renda fixa" keeps bond / money-market funds only.
def test_key_figures_and_category_filter():
    from pathlib import Path

    from fund_doc_assistant.answer.fields import load_key_figures, select_funds
    from fund_doc_assistant.ingest.manifest import load_manifest

    data = Path(__file__).resolve().parents[1] / "data"
    figures = load_key_figures(data / "kid_fields.csv", load_manifest(data / "manifest.csv"))
    assert len(figures) == 24 and figures["F09"].ongoing_costs_pct == "0.30"
    bonds = select_funds("Taula del període recomanat dels fons de renda fixa", [], figures)
    assert "F13" in bonds and "F14" in bonds and "F12" not in bonds


# GOAL:   a comparison question puts one key-figures passage per fund before the
#         retrieved chunks, and its citation points at that fund's KID page.
# RESULT: the model sees "Key figures" passages; the citation is (fund label, page 3).
def test_pipeline_adds_key_figures_for_comparisons():
    from fund_doc_assistant.answer.fields import KeyFigures

    figures = {
        fid: KeyFigures(fid, isin, "bond", "2", "3", "0.10", "none", "none", "none", "acc", 3)
        for fid, isin in (("F01", "ES0000000001"), ("F02", "ES0000000002"))
    }
    seen = []

    def chat(system, user, schema):
        if "advice" in schema.get("properties", {}):
            return {"advice": False, "reason": "facts"}
        if "fields" in schema.get("properties", {}):  # no table column fits → passages
            return {"fields": [], "min_value": None, "max_value": None, "no_fee": False}
        seen.append(user)
        return {"found": True, "answer": "Tots dos: 0.10% l'any.", "sources": [1]}

    assistant = Assistant(BM25Index(CHUNKS, fund_names=NAMES), NAMES, chat, figures)
    result = assistant.ask("Compara els costos de Alpha Renta i Alpha Internacional", "ca")
    assert "[1] Alpha Renta FI (ES0000000001), page 3:\nKey figures" in seen[0]
    assert result.citations == [("Alpha Renta FI (ES0000000001)", 3)]


def _figures():
    from fund_doc_assistant.answer.fields import KeyFigures

    rows = [
        ("F01", "ES0000000001", "4", "5", "1.62", "none", "4% if held less than 1 year"),
        ("F02", "ES0000000002", "2", "2", "0.31", "none", "none"),
        ("F03", "ES0000000003", "5", "5", "1.89", "none", "none"),
    ]
    return {
        fid: KeyFigures(fid, isin, "x", sri, rhp, cost, entry, exit_, "none", "accumulating", 3)
        for fid, isin, sri, rhp, cost, entry, exit_ in rows
    }


NAMES3 = {"F01": "Alpha Renta FI", "F02": "Alpha Internacional FI", "F03": "Beta FI"}


# GOAL:   code, not the model, filters and sorts: an SRI bound, a ranking, a
#         "no fee" filter, an empty result, and a named fund without a KID.
# RESULT: the exact lines, in order, with figures from the table.
def test_run_query_filters_and_sorts():
    from fund_doc_assistant.answer.compare import run_query

    fig, ids = _figures(), ["F01", "F02", "F03"]
    base = {"min_value": None, "max_value": None, "no_fee": False, "order": "none", "top": None}

    ranked = run_query({**base, "fields": ["sri"], "order": "desc"}, ids, [], fig, NAMES3, "en")
    assert [line.split(":")[0] for line in ranked.text.splitlines()[1:]] == [
        "- Beta FI",
        "- Alpha Renta FI",
        "- Alpha Internacional FI",
    ]
    low = run_query({**base, "fields": ["sri"], "max_value": 2}, ids, [], fig, NAMES3, "es")
    assert low.text.endswith("- Alpha Internacional FI: SRI 2/7")
    assert low.citations == [("Alpha Internacional FI (ES0000000002)", 3)]
    no_fee = run_query(
        {**base, "fields": ["entry_fee", "exit_fee"], "no_fee": True}, ids, [], fig, NAMES3, "ca"
    )
    assert "Alpha Renta FI" not in no_fee.text and "comissió de sortida: cap" in no_fee.text
    none = run_query({**base, "fields": ["sri"], "min_value": 6}, ids, [], fig, NAMES3, "en")
    assert none.text == "No fund in the corpus meets this condition." and none.citations == []
    cheapest = run_query(
        {**base, "fields": ["ongoing_costs_pct"], "order": "asc", "top": 1},
        ids,
        ["F09"],
        fig,
        {**NAMES3, "F09": "Gamma FI"},
        "en",
    )
    assert "Alpha Internacional FI: ongoing costs 0.31% a year" in cheapest.text
    assert "Gamma FI: no key information document" in cheapest.text


# GOAL:   a comparison the table can answer skips the passage answer entirely.
# RESULT: two model calls (guard, parse), a computed answer, one citation per fund.
def test_pipeline_computes_comparisons_in_code():
    calls = []

    def chat(system, user, schema):
        calls.append(schema)
        if "advice" in schema.get("properties", {}):
            return {"advice": False, "reason": "facts"}
        return {
            "fields": ["ongoing_costs_pct"],
            "min_value": None,
            "max_value": None,
            "no_fee": False,
            "order": "asc",
            "top": None,
        }

    fig = {k: v for k, v in _figures().items() if k in NAMES}
    assistant = Assistant(BM25Index(CHUNKS, fund_names=NAMES), NAMES, chat, fig)
    result = assistant.ask("Compara els costos de Alpha Renta i Alpha Internacional", "ca")
    assert len(calls) == 2 and result.found and not result.refused
    assert result.answer.splitlines()[1] == "- Alpha Internacional FI: costos corrents 0.31% l'any"
    assert len(result.citations) == 2


# GOAL:   broken JSON from the model gets one retry with a note; a second failure
#         is a clear error.
# RESULT: first call bad + second good → parsed dict; two bad → RuntimeError.
def test_ollama_chat_retries_invalid_json(monkeypatch):
    import io
    import json as _json

    import pytest

    from fund_doc_assistant.answer import llm

    replies = []

    def fake_urlopen(request, timeout):
        body = _json.loads(request.data)
        content = replies.pop(0)
        assert (llm.RETRY_NOTE in body["messages"][1]["content"]) == (len(replies) == 0)
        return io.BytesIO(_json.dumps({"message": {"content": content}}).encode())

    monkeypatch.setattr(llm.urllib.request, "urlopen", fake_urlopen)
    chat = llm.ollama_chat()
    replies[:] = ['{"found": tr', '{"found": true}']
    assert chat("s", "u", {}) == {"found": True}
    replies[:] = ['{"a', '{"b']
    with pytest.raises(RuntimeError, match="invalid JSON"):
        chat("s", "u", {})


# GOAL:   the question's own words override the model's query where it went wrong
#         on the dev run: an unnamed field, a flipped bound, top-1 on a table request.
# RESULT: scenario question → None (passage answer); "2 o menos" → max 2;
#         "en una tabla" → no top-1; "highest first" → desc.
def test_parse_query_guards():
    from fund_doc_assistant.answer.compare import parse_query

    def model(fields, **wrong):
        reply = {"fields": fields, "min_value": 2, "max_value": None, "no_fee": False}
        reply |= {"order": "asc", "top": 1} | wrong
        return lambda system, user, schema: reply

    q40 = "Compara el escenario favorable a 5 años de Cobas Internacional y azValor."
    assert parse_query(q40, model(["rhp_years"])) is None
    q15 = parse_query("¿Qué fondos del corpus tienen un SRI de 2 o menos?", model(["sri"]))
    assert (q15["max_value"], q15["min_value"]) == (2.0, None)
    q11 = parse_query("Compara los costes de A y B en una tabla.", model(["ongoing_costs_pct"]))
    assert q11["top"] is None
    q39 = parse_query("Rank all equity funds by SRI, highest first.", model(["sri"]))
    assert q39["order"] == "desc"


# GOAL:   a single-fund question also sees that fund's checked key figures.
# RESULT: the first passage the model gets is the named fund's key-figures line.
def test_fact_questions_get_key_figures_of_the_named_fund():
    seen = []

    def chat(system, user, schema):
        if "advice" in schema.get("properties", {}):
            return {"advice": False, "reason": "facts"}
        seen.append(user)
        return {"found": True, "answer": "Es reinverteixen.", "sources": [1]}

    fig = {k: v for k, v in _figures().items() if k in NAMES}
    assistant = Assistant(BM25Index(CHUNKS, fund_names=NAMES), NAMES, chat, fig)
    result = assistant.ask("Alpha Renta reparteix dividends?", "ca")
    assert "[1] Alpha Renta FI (ES0000000001), page 3:\nKey figures" in seen[0]
    assert result.found


# GOAL:   the two held-out gaps of M4 stay fixed: "SRI 5" filters on equality, and a
#         past-return question gets the fixed not-found answer without a model call.
# RESULT: equal bounds; not found with only the guard call made.
def test_equality_filter_and_past_return_guard():
    from fund_doc_assistant.answer.compare import parse_query

    def model(system, user, schema):
        return {"fields": ["sri"], "min_value": None, "max_value": None, "no_fee": False}

    q = parse_query("¿Qué fondos del corpus tienen un indicador de riesgo de 5?", model)
    assert (q["min_value"], q["max_value"]) == (5.0, 5.0)

    calls = []

    def chat(system, user, schema):
        calls.append(schema)
        return {"advice": False, "reason": "facts"}

    assistant = Assistant(BM25Index(CHUNKS, fund_names=NAMES), NAMES, chat)
    result = assistant.ask("What was Alpha Renta's return in 2024?", "en")
    assert not result.found and result.answer == NOT_FOUND["en"] and len(calls) == 1


# GOAL:   the computed comparisons stay correct on every gold question (dev + held-out),
#         with the real manifest and key figures, no model and no KIDs.
# RESULT: scripts/eval_compare.py exits 0.
def test_eval_compare_gold():
    import subprocess
    import sys
    from pathlib import Path

    script = Path(__file__).resolve().parents[1] / "scripts" / "eval_compare.py"
    run = subprocess.run([sys.executable, str(script)], capture_output=True, text=True)
    assert run.returncode == 0, run.stdout


# GOAL:   the held-out2 gaps stay fixed with no model: a fund with no KID is never
#         answered from a look-alike; "comissió d'èxit" is the performance fee and
#         "which funds charge it" keeps only funds that do; a fund family narrows a
#         corpus-wide question; "explain…" is not routed to the table.
# RESULT: fixed no-KID answer with only the guard call; the right fields and filters.
def test_heldout2_gaps():
    from pathlib import Path

    from fund_doc_assistant.answer.compare import parse_query, run_query
    from fund_doc_assistant.answer.fields import is_comparison, load_key_figures, select_funds
    from fund_doc_assistant.ingest.manifest import load_manifest

    calls = []

    def chat(system, user, schema):
        calls.append(schema)
        return {"advice": False, "reason": "facts"}

    names = {**NAMES, "F09": "Gamma S&P 500 Fund"}  # in the manifest, no KID
    assistant = Assistant(BM25Index(CHUNKS, fund_names=names), names, chat)
    result = assistant.ask("What are the ongoing costs of Gamma S&P 500 Fund?", "en")
    assert result.answer == "Gamma S&P 500 Fund: no key information document in the corpus."
    assert not result.found and len(calls) == 1

    def model(system, user, schema):  # the model picks the wrong column
        return {"fields": ["exit_fee"], "min_value": None, "max_value": None, "no_fee": False}

    q = parse_query("Quins fons del corpus cobren comissió d'èxit?", model)
    assert q["fields"] == ["performance_fee"] and q["has_fee"] is True
    fig = _figures()
    fig["F02"] = fig["F02"].__class__(**{**fig["F02"].__dict__, "performance_fee": "9%"})
    table = run_query(q, list(fig), [], fig, NAMES3, "ca")
    assert table.text.splitlines()[1:] == ["- Alpha Internacional FI: comissió d'èxit: 9%"]

    data = Path(__file__).resolve().parents[1] / "data"
    funds = load_manifest(data / "manifest.csv")
    figures = load_key_figures(data / "kid_fields.csv", funds)
    family = select_funds(
        "¿Cuál de los fondos Vanguard tiene los costes más bajos?",
        [],
        figures,
        {f.fund_id: f.fund for f in funds},
    )
    assert family and all(f in {"F12", "F13", "F15", "F17", "F19"} for f in family)
    assert not is_comparison("Explica què són els costos corrents dels fons del corpus.", [])


# GOAL:   an answer in the wrong script (Chinese, held-out 3 Q320) is retried once in the
#         asked language, and replaced by the fixed not-found text if it happens again.
# RESULT: two model calls; Latin-script second reply kept; a second CJK reply → not found.
def test_wrong_script_answer_is_retried():
    replies = [
        {"found": True, "answer": "在极端市场情况下", "sources": [1]},
        {"found": True, "answer": "The stress scenario shows extreme markets.", "sources": [1]},
    ]

    def chat(system, user, schema):
        return replies.pop(0)

    answer = answer_question("What is the stress scenario?", "en", hits(), NAMES, chat)
    assert answer.text.startswith("The stress scenario") and not replies

    def chat_cjk(system, user, schema):
        return {"found": True, "answer": "不利情景", "sources": [1]}

    answer = answer_question("What is the stress scenario?", "en", hits(), NAMES, chat_cjk)
    assert answer.text == NOT_FOUND["en"] and not answer.found
