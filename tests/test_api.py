"""
API tests for the skeleton.

PLAN
  Use FastAPI's TestClient (in-process, no server or network) to check that
  /health answers, and that /ask accepts valid input and rejects invalid input.
"""

from fastapi.testclient import TestClient

from fund_doc_assistant.main import app

client = TestClient(app)


# GOAL:   prove the service starts and the health route works.
# HOW:    call GET /health and check status code and body.
# RESULT: fails if the app can't import or the route changes.
def test_health_returns_ok():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


# GOAL:   lock the /ask contract before the real logic exists.
# HOW:    send a valid Catalan question; expect the response fields to be present.
# RESULT: later milestones can change the answer, but not break the shape silently.
def test_ask_accepts_valid_question():
    response = client.post("/ask", json={"question": "Quin és el SRI del fons?", "language": "ca"})
    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"answer", "citations", "refused"}
    assert "ca" in body["answer"]


# GOAL:   check input validation.
# HOW:    an unsupported language and an empty question must both be rejected.
# RESULT: 422 from Pydantic, with no custom code needed.
def test_ask_rejects_bad_input():
    assert client.post("/ask", json={"question": "Hola?", "language": "fr"}).status_code == 422
    assert client.post("/ask", json={"question": "", "language": "en"}).status_code == 422
