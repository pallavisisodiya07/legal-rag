from pathlib import Path

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)
LEASE = Path(__file__).resolve().parent.parent / "sample_docs" / "sample_lease.txt"


def test_health_ok():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_upload_then_query_flow():
    with open(LEASE, "rb") as f:
        up = client.post("/upload", files={"file": ("sample_lease.txt", f, "text/plain")})
    assert up.status_code == 200
    doc_id = up.json()["doc_id"]
    assert up.json()["num_chunks"] >= 1

    r = client.post("/query", json={"doc_id": doc_id, "question": "How much is the monthly rent?"})
    assert r.status_code == 200
    body = r.json()
    assert "disclaimer" in body and body["disclaimer"]
    assert isinstance(body["sources"], list)


def test_query_unknown_doc_returns_404():
    r = client.post("/query", json={"doc_id": "does-not-exist", "question": "anything"})
    assert r.status_code == 404


def test_irrelevant_question_abstains_via_api():
    with open(LEASE, "rb") as f:
        up = client.post("/upload", files={"file": ("sample_lease.txt", f, "text/plain")})
    doc_id = up.json()["doc_id"]
    r = client.post("/query", json={"doc_id": doc_id, "question": "Tell me a joke about penguins."})
    assert r.status_code == 200
    assert r.json()["abstained"] is True
