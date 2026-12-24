"""Test configuration.

Default: SQLite file database + deterministic hash embeddings + no LLM key, so the suite
needs no PostgreSQL server, no model download and no API credentials.

Set TEST_DATABASE_URL to a PostgreSQL database with pgvector available to run the same
suite (including the real `<=>` vector search) against PostgreSQL.
"""
import json
import os
import tempfile
from pathlib import Path

_TMP_DIR = tempfile.mkdtemp(prefix="ticket-triage-tests-")
os.environ["DATABASE_URL"] = os.environ.get("TEST_DATABASE_URL") or f"sqlite:///{_TMP_DIR}/test.db"
os.environ["EMBEDDING_PROVIDER"] = "hash"
os.environ["EMBEDDING_DIMENSION"] = "384"
os.environ["SEED_KNOWLEDGE_BASE"] = "false"
os.environ["RETRIEVAL_MIN_SIMILARITY"] = "0.05"
os.environ["LLM_API_KEY"] = ""
os.environ["OPENAI_API_KEY"] = ""
os.environ["LLM_BASE_URL"] = ""

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from langchain_core.language_models.fake_chat_models import FakeListChatModel  # noqa: E402
from sqlalchemy import text  # noqa: E402

from app.db.database import get_engine, get_session_factory  # noqa: E402
from app.db.models import Base  # noqa: E402
from app.main import app  # noqa: E402
from app.services import llm, rag_service  # noqa: E402

KNOWLEDGE_DIR = Path(__file__).resolve().parents[1] / "knowledge_base"


@pytest.fixture(autouse=True)
def _clean_database():
    engine = get_engine()
    if engine.dialect.name == "postgresql":
        with engine.begin() as connection:
            connection.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)
    yield


@pytest.fixture
def db():
    session = get_session_factory()()
    try:
        yield session
    finally:
        session.close()


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def knowledge_base(db):
    """Ingest the bundled sample documentation."""
    documents = [
        rag_service.ingest_document(db, path.name, path.read_bytes()) for path in sorted(KNOWLEDGE_DIR.glob("*.md"))
    ]
    assert len(documents) == 6
    return documents


@pytest.fixture
def fake_llm(monkeypatch):
    """Replace the chat model with a scripted fake. Returns a function taking the responses."""

    def _install(*responses):
        texts = [r if isinstance(r, str) else json.dumps(r) for r in responses]
        model = FakeListChatModel(responses=texts)
        monkeypatch.setattr(llm, "get_chat_model", lambda: model)
        return model

    return _install


@pytest.fixture
def failing_llm(monkeypatch):
    def _install(exception: Exception):
        class _Broken(FakeListChatModel):
            def _call(self, *args, **kwargs):
                raise exception

        monkeypatch.setattr(llm, "get_chat_model", lambda: _Broken(responses=["unused"]))

    return _install


LOGIN_TICKET = {
    "title": "Cannot log in after password reset",
    "description": "I reset my password yesterday but the login page still says my account is locked out.",
}
PAYMENT_TICKET = {
    "title": "Charged twice for the same payment",
    "description": "My credit card was charged twice at checkout for one order. Please refund the duplicate charge.",
}

VALID_CLASSIFICATION = {
    "category": "Payments",
    "priority": "HIGH",
    "underlying_issue": "Duplicate card charge on a single order",
    "explanation": "The customer reports two charges for one checkout.",
    "confidence": 0.93,
}
VALID_RESOLUTION = {
    "sufficient_context": True,
    "resolution": "One of the two charges is likely a pending authorisation that will be released automatically.",
    "troubleshooting_steps": ["Compare both transactions in the payments console.", "Refund the captured duplicate."],
    "cited_sources": [1],
}


def create_ticket(client, payload=None):
    response = client.post("/api/v1/tickets", json=payload or LOGIN_TICKET)
    assert response.status_code == 201, response.text
    return response.json()
