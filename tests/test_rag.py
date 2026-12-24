import io
import math
import os
import uuid

import pytest
from pypdf import PdfWriter
from pypdf.generic import DictionaryObject, NameObject, StreamObject

from app.core.config import get_settings
from app.core.enums import AISource, TicketCategory, TicketPriority
from app.core.exceptions import EmbeddingError, RetrievalError
from app.db.models import AISuggestion, KnowledgeChunk
from app.schemas.ai import ClassificationResult
from app.schemas.knowledge import RetrievedChunk
from app.services import embedding_service, rag_service, resolution_service
from app.utils import document_parser
from tests.conftest import PAYMENT_TICKET, VALID_CLASSIFICATION, VALID_RESOLUTION, create_ticket

CLASSIFICATION = ClassificationResult(
    category=TicketCategory.PAYMENTS,
    priority=TicketPriority.HIGH,
    underlying_issue="Duplicate charge",
    explanation="Two charges for one order.",
    confidence=0.9,
)


def _chunk(content: str, name: str = "sample_payment_troubleshooting.md", similarity: float = 0.5) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=uuid.uuid4(), document_id=uuid.uuid4(), document_name=name, chunk_index=0,
        content=content, similarity=similarity,
    )


# ---- embeddings ------------------------------------------------------------------------


def test_embedding_generation_shape_and_determinism():
    texts = ["Card payment declined at checkout", "Reset your password from the sign-in page"]
    first = embedding_service.embed_texts(texts)
    second = embedding_service.embed_texts(texts)
    assert first == second
    assert len(first) == 2 and all(len(v) == 384 for v in first)
    for vector in first:
        assert math.isclose(math.sqrt(sum(x * x for x in vector)), 1.0, rel_tol=1e-6)
    assert first[0] != first[1]


def test_embedding_similarity_reflects_shared_content():
    query = embedding_service.embed_query("customer card payment was declined")
    related, unrelated = embedding_service.embed_texts(
        ["Card payment declined: ask the customer for the decline code", "Monthly statements are generated on the first day"]
    )
    dot = lambda a, b: sum(x * y for x, y in zip(a, b))  # noqa: E731
    assert dot(query, related) > dot(query, unrelated)


def test_embedding_dimension_mismatch_is_reported(monkeypatch):
    monkeypatch.setattr(embedding_service, "get_embeddings", lambda: embedding_service.HashEmbeddings(8))
    with pytest.raises(EmbeddingError):
        embedding_service.embed_texts(["hello world"])


@pytest.mark.skipif(not os.environ.get("RUN_MODEL_TESTS"), reason="set RUN_MODEL_TESTS=1 to download and test the real model")
def test_sentence_transformer_embeddings_are_semantic():
    model = embedding_service.SentenceTransformerEmbeddings("sentence-transformers/all-MiniLM-L6-v2")
    query = model.embed_query("I forgot my password and cannot sign in")
    related, unrelated = model.embed_documents(
        ["Steps to reset account credentials when a user is unable to log in", "Wire transfers settle the next business day"]
    )
    assert len(query) == 384
    dot = lambda a, b: sum(x * y for x, y in zip(a, b))  # noqa: E731
    assert dot(query, related) > dot(query, unrelated) + 0.2


# ---- ingestion -------------------------------------------------------------------------


def test_upload_markdown_document_persists_chunks_and_embeddings(client, db):
    content = (rag_service.get_settings().knowledge_base_dir / "sample_api_errors.md").read_bytes()
    response = client.post("/api/v1/knowledge/upload", files={"file": ("api_errors.md", content, "text/markdown")})
    assert response.status_code == 201, response.text
    document = response.json()
    assert document["filename"] == "api_errors.md"
    assert document["content_type"] == "text/markdown"
    assert document["chunk_count"] >= 3
    assert document["embedding_model"] == "hash-384"

    chunks = db.query(KnowledgeChunk).order_by(KnowledgeChunk.chunk_index).all()
    assert len(chunks) == document["chunk_count"]
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    assert all(len(c.embedding) == 384 for c in chunks)
    assert all(len(c.content) <= get_settings().chunk_size for c in chunks)
    assert chunks[0].chunk_metadata["source"] == "api_errors.md"

    listing = client.get("/api/v1/knowledge/documents").json()
    assert listing["total"] == 1 and listing["items"][0]["id"] == document["id"]


def test_upload_txt_and_pdf_documents(client):
    text_response = client.post(
        "/api/v1/knowledge/upload",
        files={"file": ("notes.txt", b"Refunds are returned to the original payment method within ten days.", "text/plain")},
    )
    assert text_response.status_code == 201
    assert text_response.json()["chunk_count"] == 1

    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    buffer = io.BytesIO()
    writer.write(buffer)
    blank_pdf = client.post(
        "/api/v1/knowledge/upload", files={"file": ("blank.pdf", buffer.getvalue(), "application/pdf")}
    )
    assert blank_pdf.status_code == 422  # a PDF is parsed, but one without text is refused
    assert blank_pdf.json()["error"]["code"] == "document_processing_error"


def _pdf_with_text(text: str) -> bytes:
    writer = PdfWriter()
    page = writer.add_blank_page(width=400, height=200)
    font = DictionaryObject(
        {NameObject("/Type"): NameObject("/Font"), NameObject("/Subtype"): NameObject("/Type1"), NameObject("/BaseFont"): NameObject("/Helvetica")}
    )
    page[NameObject("/Resources")] = DictionaryObject(
        {NameObject("/Font"): DictionaryObject({NameObject("/F1"): writer._add_object(font)})}
    )
    stream = StreamObject()
    stream._data = f"BT /F1 12 Tf 20 100 Td ({text}) Tj ET".encode("latin-1")
    page[NameObject("/Contents")] = writer._add_object(stream)
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def test_pdf_text_is_extracted_and_ingested(client, db):
    pdf = _pdf_with_text("Reset the password from the settings page after verifying identity")
    assert "Reset the password from the settings page" in document_parser.extract_text("guide.pdf", pdf)

    response = client.post("/api/v1/knowledge/upload", files={"file": ("guide.pdf", pdf, "application/pdf")})
    assert response.status_code == 201, response.text
    assert response.json()["content_type"] == "application/pdf"
    chunks = rag_service.retrieve(db, "how to reset the password")
    assert chunks and chunks[0].document_name == "guide.pdf"


def test_upload_rejects_bad_documents(client):
    unsupported = client.post("/api/v1/knowledge/upload", files={"file": ("virus.exe", b"MZ", "application/octet-stream")})
    assert unsupported.status_code == 415

    empty = client.post("/api/v1/knowledge/upload", files={"file": ("empty.txt", b"   ", "text/plain")})
    assert empty.status_code == 422

    corrupt = client.post("/api/v1/knowledge/upload", files={"file": ("broken.pdf", b"not a pdf at all", "application/pdf")})
    assert corrupt.status_code == 422
    assert corrupt.json()["error"]["code"] == "document_processing_error"

    binary = client.post("/api/v1/knowledge/upload", files={"file": ("bin.txt", b"\xff\xfe\xfd\x00\x81", "text/plain")})
    assert binary.status_code == 422

    assert client.post("/api/v1/knowledge/upload").status_code == 422
    assert client.get("/api/v1/knowledge/documents").json()["total"] == 0


def test_duplicate_upload_is_a_conflict(client):
    files = {"file": ("a.txt", b"Card refunds take five to ten business days to appear.", "text/plain")}
    assert client.post("/api/v1/knowledge/upload", files=files).status_code == 201
    duplicate = client.post("/api/v1/knowledge/upload", files=files)
    assert duplicate.status_code == 409


def test_delete_document_removes_its_chunks(client, db):
    files = {"file": ("a.txt", b"Card refunds take five to ten business days to appear.", "text/plain")}
    document_id = client.post("/api/v1/knowledge/upload", files=files).json()["id"]
    assert db.query(KnowledgeChunk).count() == 1

    assert client.delete(f"/api/v1/knowledge/documents/{document_id}").status_code == 204
    db.expire_all()
    assert db.query(KnowledgeChunk).count() == 0
    assert client.delete(f"/api/v1/knowledge/documents/{document_id}").status_code == 404


def test_seed_knowledge_base_is_idempotent(db):
    assert rag_service.seed_knowledge_base(db) == 6
    assert rag_service.seed_knowledge_base(db) == 0


# ---- retrieval -------------------------------------------------------------------------


@pytest.mark.parametrize(
    "query, expected_document",
    [
        ("My card payment was declined with code 51 insufficient funds", "sample_payment_troubleshooting.md"),
        ("The API returns 429 too many requests, what is the rate limit?", "sample_api_errors.md"),
        ("I forgot my password and the reset email does not arrive", "sample_authentication.md"),
        ("International wire transfer to an IBAN is still pending", "sample_banking_services.md"),
        ("I want to close my account and transfer the remaining balance", "sample_account_management.md"),
        ("The mobile app crashes after the update, I already tried to reinstall", "sample_general_troubleshooting.md"),
    ],
)
def test_vector_similarity_retrieval_finds_the_right_document(db, knowledge_base, query, expected_document):
    chunks = rag_service.retrieve(db, query)
    assert 1 <= len(chunks) <= 5
    assert chunks[0].document_name == expected_document
    similarities = [c.similarity for c in chunks]
    assert similarities == sorted(similarities, reverse=True)
    assert all(c.content and c.document_id for c in chunks)


def test_retrieval_returns_at_most_top_k(db, knowledge_base, monkeypatch):
    monkeypatch.setattr(get_settings(), "retrieval_min_similarity", -1.0)
    assert len(rag_service.retrieve(db, "payment card refund transfer password api")) == 5
    assert len(rag_service.retrieve(db, "payment", k=2)) == 2


def test_retrieval_filters_irrelevant_matches(db, knowledge_base):
    assert rag_service.retrieve(db, "zebra giraffe volcano saxophone") == []


def test_retrieval_with_empty_knowledge_base(db):
    assert rag_service.retrieve(db, "payment declined") == []


def test_vector_search_database_error_becomes_retrieval_error(db, knowledge_base, monkeypatch):
    from sqlalchemy.exc import OperationalError

    from app.repositories import knowledge_repository

    def broken(*args, **kwargs):
        raise OperationalError("SELECT", {}, Exception("connection lost"))

    monkeypatch.setattr(knowledge_repository, "search_similar", broken)
    with pytest.raises(RetrievalError):
        rag_service.retrieve(db, "payment declined")


def test_rag_context_is_numbered_and_names_sources(db, knowledge_base):
    chunks = rag_service.retrieve(db, "customer was charged twice, duplicate charge refund")
    context = rag_service.build_context(chunks)
    assert context.startswith(f"[1] Source: {chunks[0].document_name} (section {chunks[0].chunk_index + 1})")
    for number, chunk in enumerate(chunks, start=1):
        assert f"[{number}] Source: {chunk.document_name}" in context
        assert chunk.content in context


# ---- resolution generation -------------------------------------------------------------


def test_fallback_resolution_is_labelled_and_built_from_documents():
    chunks = [_chunk("## Duplicate charge\n1. Look up both transactions in the payments console.\n2. Refund the duplicate from the console.")]
    outcome = resolution_service.generate("Charged twice", "Charged twice.", CLASSIFICATION, chunks)
    assert outcome.source == AISource.FALLBACK and outcome.is_fallback
    assert outcome.grounded is True
    assert outcome.resolution_text.startswith(resolution_service.FALLBACK_LABEL)
    assert "sample_payment_troubleshooting.md" in outcome.resolution_text
    assert outcome.troubleshooting_steps == [
        "Look up both transactions in the payments console.",
        "Refund the duplicate from the console.",
    ]
    assert outcome.sources[0]["document_name"] == "sample_payment_troubleshooting.md"


def test_no_documents_means_no_generated_answer(fake_llm):
    model = fake_llm(VALID_RESOLUTION)
    outcome = resolution_service.generate("Charged twice", "Charged twice.", CLASSIFICATION, [])
    assert outcome.grounded is False
    assert outcome.resolution_text.startswith(resolution_service.NO_CONTEXT_LABEL)
    assert outcome.troubleshooting_steps == [] and outcome.sources == []
    assert model.i == 0  # the LLM was never called


def test_llm_resolution_keeps_only_valid_citations(fake_llm):
    fake_llm({**VALID_RESOLUTION, "cited_sources": [2, 9]})
    chunks = [_chunk("first", "a.md"), _chunk("second", "b.md")]
    outcome = resolution_service.generate("Charged twice", "Charged twice.", CLASSIFICATION, chunks)
    assert outcome.source == AISource.LLM and outcome.grounded
    assert outcome.resolution_text == VALID_RESOLUTION["resolution"]
    assert [s["cited"] for s in outcome.sources] == [False, True]
    assert outcome.metadata == {"cited_snippets": [2]}


def test_llm_answer_without_citations_is_discarded(fake_llm):
    fake_llm({**VALID_RESOLUTION, "cited_sources": []})
    outcome = resolution_service.generate("Charged twice", "Charged twice.", CLASSIFICATION, [_chunk("1. Refund the duplicate charge from the console.")])
    assert outcome.source == AISource.FALLBACK
    assert outcome.metadata == {"fallback_reason": "llm_invalid_output"}
    assert VALID_RESOLUTION["resolution"] not in outcome.resolution_text


def test_llm_reporting_insufficient_context_yields_ungrounded_notice(fake_llm):
    fake_llm({"sufficient_context": False, "resolution": "The documentation does not cover this problem.", "troubleshooting_steps": [], "cited_sources": []})
    outcome = resolution_service.generate("Charged twice", "Charged twice.", CLASSIFICATION, [_chunk("unrelated text")])
    assert outcome.grounded is False
    assert outcome.metadata["fallback_reason"] == "llm_reported_insufficient_context"


def test_prompt_contains_ticket_and_retrieved_context(fake_llm, monkeypatch):
    captured = {}
    model = fake_llm(VALID_RESOLUTION)
    original = type(model)._call

    def spy(self, messages, *args, **kwargs):
        captured["prompt"] = "\n".join(str(m.content) for m in messages)
        return original(self, messages, *args, **kwargs)

    monkeypatch.setattr(type(model), "_call", spy)
    resolution_service.generate("Charged twice", "Two charges on my card.", CLASSIFICATION, [_chunk("Refund the duplicate.")], reviewer_feedback="Too vague")
    prompt = captured["prompt"]
    assert "Use ONLY the numbered documentation snippets" in prompt
    assert "[1] Source: sample_payment_troubleshooting.md" in prompt
    assert "Refund the duplicate." in prompt
    assert "Two charges on my card." in prompt
    assert "Too vague" in prompt


def test_full_pipeline_with_llm_persists_grounded_suggestion(client, db, knowledge_base, fake_llm):
    fake_llm(VALID_CLASSIFICATION, VALID_RESOLUTION)
    ticket = create_ticket(client, PAYMENT_TICKET)

    body = client.get(f"/api/v1/tickets/{ticket['id']}/ai-suggestion").json()
    assert body["ticket_status"] == "PENDING_REVIEW"
    assert body["classification"]["source"] == "llm"
    suggestion = body["suggestion"]
    assert suggestion["source"] == "llm" and suggestion["is_fallback"] is False
    assert suggestion["grounded"] is True
    assert suggestion["status"] == "PENDING_REVIEW"  # never approved automatically
    assert suggestion["resolution_text"] == VALID_RESOLUTION["resolution"]
    assert suggestion["troubleshooting_steps"] == VALID_RESOLUTION["troubleshooting_steps"]
    assert suggestion["sources"][0]["document_name"] == "sample_payment_troubleshooting.md"
    assert suggestion["sources"][0]["cited"] is True
    assert db.query(AISuggestion).count() == 1


def test_pipeline_fallback_mode_uses_documentation(client, knowledge_base):
    ticket = create_ticket(client, PAYMENT_TICKET)
    suggestion = client.get(f"/api/v1/tickets/{ticket['id']}/ai-suggestion").json()["suggestion"]
    assert suggestion["is_fallback"] is True and suggestion["grounded"] is True
    assert suggestion["resolution_text"].startswith("[FALLBACK MODE")
    assert suggestion["sources"][0]["document_name"] == "sample_payment_troubleshooting.md"
    assert len(suggestion["troubleshooting_steps"]) >= 1


def test_pipeline_survives_retrieval_failure(client, monkeypatch):
    def broken(*args, **kwargs):
        raise RetrievalError("Vector similarity search failed")

    monkeypatch.setattr(rag_service, "retrieve", broken)
    ticket = create_ticket(client, PAYMENT_TICKET)
    body = client.get(f"/api/v1/tickets/{ticket['id']}/ai-suggestion").json()
    assert body["ticket_status"] == "PENDING_REVIEW"
    assert body["suggestion"]["grounded"] is False
    assert body["suggestion"]["ai_metadata"]["retrieval_error"] == "vector_retrieval_error"


def test_analyze_endpoint_sync_and_async(client, knowledge_base):
    ticket = create_ticket(client, PAYMENT_TICKET)

    accepted = client.post(f"/api/v1/tickets/{ticket['id']}/analyze")
    assert accepted.status_code == 202
    assert accepted.json()["message"]

    waited = client.post(f"/api/v1/tickets/{ticket['id']}/analyze", params={"wait": "true"})
    assert waited.status_code == 200
    assert waited.json()["suggestion"]["status"] == "PENDING_REVIEW"

    suggestions = client.get(f"/api/v1/tickets/{ticket['id']}").json()
    assert suggestions["status"] == "PENDING_REVIEW"
    assert client.post(f"/api/v1/tickets/{uuid.uuid4()}/analyze").status_code == 404


def test_only_one_suggestion_is_pending_after_reanalysis(client, db, knowledge_base):
    ticket = create_ticket(client, PAYMENT_TICKET)
    client.post(f"/api/v1/tickets/{ticket['id']}/analyze", params={"wait": "true"})
    statuses = sorted(s.status for s in db.query(AISuggestion).all())
    assert statuses == ["PENDING_REVIEW", "SUPERSEDED", "SUPERSEDED"] or statuses == ["PENDING_REVIEW", "SUPERSEDED"]


def test_ai_suggestion_404_before_analysis(client, db):
    from app.schemas.tickets import TicketCreate
    from app.services import ticket_service

    ticket = ticket_service.create_ticket(db, TicketCreate(**PAYMENT_TICKET))
    response = client.get(f"/api/v1/tickets/{ticket.id}/ai-suggestion")
    assert response.status_code == 404
