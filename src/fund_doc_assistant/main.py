"""
FastAPI entry point for fund-doc-assistant.

PLAN
  1. Create the FastAPI app with a title and version, so /docs shows something useful.
  2. Expose GET /health, which Docker and CI use to check the service is alive, and
     GET /, a one-page demo front end (web.py) that calls /ask.
  3. Expose POST /ask: advice guardrail → retrieval → grounded answer with citations
     (answer/pipeline.py). The assistant is built on first use and reused; if the
     corpus isn't built or Ollama isn't running, /ask returns 503 with the fix.
"""

from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from fund_doc_assistant import __version__
from fund_doc_assistant.answer.pipeline import Assistant
from fund_doc_assistant.web import PAGE

# GOAL:   one application object that uvicorn (local) and Docker (CMD) both start.
# HOW:    FastAPI() with metadata; the version comes from the package so it has one source.
# RESULT: `uvicorn fund_doc_assistant.main:app` serves the API and /docs.
app = FastAPI(
    title="fund-doc-assistant",
    version=__version__,
    description="Answers questions about public fund KIDs (CA/ES/EN), citing document and page.",
)


# GOAL:   a cheap liveness check for Docker HEALTHCHECK and the CI smoke test.
# HOW:    return a fixed JSON body; no external calls, so it can't fail for unrelated reasons.
# RESULT: GET /health → {"status": "ok", "version": "0.1.0"}.
@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "version": __version__}


# GOAL:   a page a person can use without /docs (the demo GIF is recorded here).
# HOW:    return the static page from web.py; it calls POST /ask from the browser.
# RESULT: GET / → the demo page.
@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def home() -> str:
    return PAGE


# GOAL:   fix the request/response contract of the future question-answering endpoint.
# HOW:    Pydantic models validate input (non-empty question, one of three languages).
# RESULT: bad input gets a 422 automatically.
class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    language: Literal["ca", "es", "en"] = "en"


class Citation(BaseModel):
    document: str  # fund name + ISIN of the KID
    page: int  # 1-based page number in the PDF


class AskResponse(BaseModel):
    answer: str
    citations: list[Citation]
    refused: bool = False  # True when the question asks for personal investment advice


_assistant: Assistant | None = None


# GOAL:   build the assistant once, lazily, so /health works even without a corpus.
# HOW:    called inside /ask (after input validation, so bad input is still a 422);
#         tests set main._assistant to an assistant with a fake model.
# RESULT: the shared Assistant, or a 503 explaining what to set up.
def get_assistant() -> Assistant:
    global _assistant
    if _assistant is None:
        try:
            _assistant = Assistant.from_env()
        except (FileNotFoundError, RuntimeError) as error:
            raise HTTPException(status_code=503, detail=str(error)) from error
    return _assistant


# GOAL:   answer a question about the funds in the corpus.
# HOW:    Assistant.ask; model/Ollama failures become 503 rather than a stack trace.
# RESULT: answer text, citations (document + page) and whether it was refused.
@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    assistant = get_assistant()
    try:
        result = assistant.ask(request.question, request.language)
    except RuntimeError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    return AskResponse(
        answer=result.answer,
        citations=[Citation(document=d, page=p) for d, p in result.citations],
        refused=result.refused,
    )
