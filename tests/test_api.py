"""
API tests: health, input validation, and a clear error when the corpus is missing.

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


# GOAL:   without a built corpus, /ask explains what to do instead of crashing.
# HOW:    point FDA_DATA_DIR at an empty folder.
# RESULT: 503 with a message that names the scripts to run.
def test_ask_without_corpus_returns_503(tmp_path, monkeypatch):
    import fund_doc_assistant.main as main

    monkeypatch.setenv("FDA_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(main, "_assistant", None)
    response = client.post("/ask", json={"question": "Quin és el SRI del fons?", "language": "ca"})
    assert response.status_code == 503
    assert "build_chunks.py" in response.json()["detail"]


# GOAL:   check input validation.
# HOW:    an unsupported language and an empty question must both be rejected.
# RESULT: 422 from Pydantic, with no custom code needed.
def test_ask_rejects_bad_input():
    assert client.post("/ask", json={"question": "Hola?", "language": "fr"}).status_code == 422
    assert client.post("/ask", json={"question": "", "language": "en"}).status_code == 422


# GOAL:   the demo page is served and talks to /ask.
# HOW:    GET / and look for the form and the fetch call.
# RESULT: fails if the page or its wiring disappears.
def test_home_page_serves_the_demo():
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert 'fetch("/ask"' in response.text and "textContent" in response.text
