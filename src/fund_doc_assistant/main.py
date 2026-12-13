"""
FastAPI entry point for fund-doc-assistant (milestone P1-M2: skeleton).

PLAN
  1. Create the FastAPI app with a title and version, so /docs shows something useful.
  2. Expose GET /health, which Docker and CI use to check the service is alive.
  3. Expose a placeholder POST /ask that validates its input and says "not implemented yet".
     Retrieval and answering arrive in M3 and M4. The endpoint exists now so the API shape
     (question + language in, answer + citations out) is fixed early and tests can lock it.
"""

from typing import Literal

from fastapi import FastAPI
from pydantic import BaseModel, Field

from fund_doc_assistant import __version__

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


# GOAL:   fix the request/response contract of the future question-answering endpoint.
# HOW:    Pydantic models validate input (non-empty question, one of three languages).
# RESULT: bad input gets a 422 automatically; good input gets a clear "not implemented" answer.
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


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    # Placeholder until M3/M4: echo the language so tests can check the wiring end to end.
    return AskResponse(
        answer=f"Not implemented yet (language: {request.language}).",
        citations=[],
    )
