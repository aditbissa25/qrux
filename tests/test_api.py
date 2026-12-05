"""The Flask API answers every endpoint the web app uses."""
import pytest


@pytest.fixture(scope="module")
def client():
    import server
    return server.app.test_client()


def test_health_and_info(client):
    assert client.get("/api/health").get_json()["engine"] == "python"
    j = client.get("/api/info").get_json()
    assert j["info"]["labels"] and "ROOT" in j["grammar"]


def test_analyze(client):
    a = client.post("/api/analyze", json={"text": "Compare TCP and UDP."}).get_json()
    assert a["prediction"]["label"] == "comparison"


def test_learning_travels_in_the_request_context(client):
    q = "Entropy?"
    base = client.post("/api/analyze", json={"text": q}).get_json()["prediction"]["label"]
    target = "application" if base != "application" else "explanation"
    a = client.post("/api/analyze", json={"text": q, "ctx": {"corrections": [{"text": q, "label": target}]}}).get_json()
    assert a["prediction"]["label"] == target
    assert client.post("/api/analyze", json={"text": q}).get_json()["prediction"]["label"] == base


def test_evaluate_slice_and_reports(client):
    r = client.post("/api/evaluate", json={"split": "test", "start": 0, "end": 20}).get_json()
    assert r["n"] == 20 and r["total"] == 440
    assert "test" in client.get("/api/reports/eval_report").get_json()


def test_grammar_compile_errors(client):
    r = client.post("/api/grammar/compile", json={"text": "S -> NOPE {definition}"}).get_json()
    assert r["ok"] is False and r["errors"]
