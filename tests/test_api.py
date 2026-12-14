"""HTTP API and trace-inspector UI tests."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from evidencelens.api import create_app
from evidencelens.config import Settings
from evidencelens.index.indexer import Indexer
from evidencelens.ingest.service import Ingestor
from evidencelens.store.database import Database
from tests.fakes import BagOfWordsEmbedder, KeywordReranker, ScriptedLLM

VOCABULARY = [
    "retrieval",
    "lexical",
    "dense",
    "reranking",
    "evidence",
    "hybrid",
    "signals",
    "precision",
]

DOCUMENT = """# Retrieval

Hybrid retrieval fuses lexical and dense signals.

## Reranking

Reranking improves precision of retrieved evidence.
"""


@pytest.fixture()
def client(tmp_path: Path) -> TestClient:
    settings = Settings(data_dir=tmp_path / "data")
    database = Database(settings.database_path)
    database.initialize()
    source = tmp_path / "paper.md"
    source.write_text(DOCUMENT, encoding="utf-8")
    ingested = Ingestor(database).ingest_path(source)
    Indexer(database, BagOfWordsEmbedder(VOCABULARY), target_tokens=64).index_document(
        ingested.document_id
    )
    app = create_app(
        settings,
        embedder=BagOfWordsEmbedder(VOCABULARY),
        reranker=KeywordReranker(),
        llm=ScriptedLLM(["Hybrid retrieval fuses signals [E1]."]),
    )
    return TestClient(app)


def test_health(client: TestClient) -> None:
    response = client.get("/api/health")
    assert response.status_code == 200
    body = response.json()
    assert body["database"] is True
    assert body["disk_free_mb"] is not None


def test_documents_and_detail(client: TestClient) -> None:
    documents = client.get("/api/documents").json()
    assert len(documents) == 1
    document = documents[0]
    assert document["section_count"] >= 3

    detail = client.get(f"/api/documents/{document['id']}")
    assert detail.status_code == 200
    body = detail.json()
    assert body["content_length"] > 0
    assert body["sections"]


def test_document_not_found(client: TestClient) -> None:
    assert client.get("/api/documents/doc_missing").status_code == 404


def test_lexical_search(client: TestClient) -> None:
    response = client.post("/api/search", json={"query": "reranking", "mode": "lexical"})
    assert response.status_code == 200
    hits = response.json()
    assert hits
    assert "reranking" in hits[0]["text"].lower()


def test_ask_records_a_trace(client: TestClient) -> None:
    response = client.post(
        "/api/ask",
        json={
            "question": "What does hybrid retrieval do?",
            "verification": "off",
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["citations"] == ["E1"]
    assert body["status"] == "succeeded"

    trace = client.get(f"/api/traces/{body['trace_id'][:12]}")
    assert trace.status_code == 200
    stages = trace.json()["stages"]
    assert stages[0]["name"] == "manifest"
    assert stages[1]["name"] == "plan"

    listing = client.get("/api/traces")
    assert listing.status_code == 200
    assert listing.json()[0]["id"] == body["trace_id"]


def test_ui_is_served(client: TestClient) -> None:
    response = client.get("/")
    assert response.status_code == 200
    assert "EvidenceLens" in response.text


def test_conversation_endpoint(client: TestClient) -> None:
    created = client.post("/api/conversations")
    assert created.status_code == 200
    conversation_id = created.json()["id"]

    response = client.post(
        "/api/ask",
        json={
            "question": "What does hybrid retrieval do?",
            "verification": "off",
            "conversation_id": conversation_id,
        },
    )
    assert response.status_code == 200, response.text
    assert response.json()["conversation_id"] == conversation_id


def test_missing_database_returns_503(tmp_path: Path) -> None:
    app = create_app(Settings(data_dir=tmp_path / "absent"))
    client = TestClient(app)
    assert client.get("/api/health").json()["database"] is False
    assert client.get("/api/documents").status_code == 503


def test_ask_without_llm_returns_400(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path / "data")
    Database(settings.database_path).initialize()
    app = create_app(settings, llm=None)
    client = TestClient(app)
    response = client.post("/api/ask", json={"question": "anything"})
    assert response.status_code == 400
    assert "no LLM configured" in response.json()["detail"]


def test_api_token_is_enforced(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path / "data")
    Database(settings.database_path).initialize()
    client = TestClient(create_app(settings, api_token="secret"))

    # Health is intentionally public for container healthchecks.
    assert client.get("/api/health").status_code == 200
    assert client.get("/api/documents").status_code == 401
    assert (
        client.get("/api/documents", headers={"Authorization": "Bearer wrong"}).status_code == 401
    )
    assert (
        client.get("/api/documents", headers={"Authorization": "Bearer secret"}).status_code == 200
    )
    assert client.get("/").status_code == 200
