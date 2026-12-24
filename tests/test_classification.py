import httpx
import pytest
from pydantic import ValidationError

from app.core.enums import AISource, TicketCategory, TicketPriority
from app.db.models import TicketClassification
from app.schemas.ai import ClassificationResult
from app.services import classification_service
from tests.conftest import PAYMENT_TICKET, VALID_CLASSIFICATION, VALID_RESOLUTION, create_ticket


@pytest.mark.parametrize(
    "title, description, expected",
    [
        ("Cannot log in", "My password is rejected and the 2FA code does not work.", TicketCategory.AUTHENTICATION),
        ("Wire transfer delayed", "My wire transfer to an IBAN account is still pending.", TicketCategory.BANKING_SERVICES),
        ("Charged twice", "My credit card was charged twice, I need a refund.", TicketCategory.PAYMENTS),
        ("Change my email", "I want to update my email address and phone number on my profile.", TicketCategory.ACCOUNT_MANAGEMENT),
        ("App crashes", "The mobile app crashes and freezes on a white screen.", TicketCategory.TECHNICAL_ISSUES),
        ("Webhook failing", "Our API integration gets 429 rate limit responses on the endpoint.", TicketCategory.API_INTEGRATION),
        ("Hours", "Wondering about the branch on Elm Street, nothing wrong.", TicketCategory.GENERAL_SUPPORT),
    ],
)
def test_fallback_classifier_categories(title, description, expected):
    result = classification_service.fallback_classify(title, description)
    assert result.category == expected
    assert 0.0 <= result.confidence <= 1.0
    assert "fallback" in result.explanation.lower()


@pytest.mark.parametrize(
    "description, expected",
    [
        ("There is an unauthorized transaction on my account, I think it is fraud.", TicketPriority.CRITICAL),
        ("I cannot access my statement and it is urgent.", TicketPriority.HIGH),
        ("The exported statement has an odd column order.", TicketPriority.MEDIUM),
        ("Just a question: how do I download a statement?", TicketPriority.LOW),
    ],
)
def test_fallback_priority_assignment(description, expected):
    assert classification_service.fallback_classify("Statement", description).priority == expected


def test_fallback_classifier_is_deterministic():
    args = ("Payment declined", "My card payment was declined at checkout.")
    assert classification_service.fallback_classify(*args) == classification_service.fallback_classify(*args)


def test_classify_without_api_key_uses_fallback():
    outcome = classification_service.classify("Charged twice", "My card was charged twice.")
    assert outcome.source == AISource.FALLBACK
    assert outcome.model_name is None
    assert outcome.metadata == {"fallback_reason": "llm_not_configured"}


def test_classify_with_llm_returns_validated_output(fake_llm):
    fake_llm(VALID_CLASSIFICATION)
    outcome = classification_service.classify("Charged twice", "My card was charged twice.")
    assert outcome.source == AISource.LLM
    assert outcome.result.category == TicketCategory.PAYMENTS
    assert outcome.result.priority == TicketPriority.HIGH
    assert outcome.result.confidence == 0.93


def test_llm_output_in_markdown_fence_and_loose_casing_is_accepted(fake_llm):
    fake_llm('```json\n{"category": "api_integration", "priority": "critical", "underlying_issue": "Webhook down", '
             '"explanation": "Webhooks are not delivered.", "confidence": 0.8}\n```')
    outcome = classification_service.classify("Webhooks", "No webhooks are delivered.")
    assert outcome.source == AISource.LLM
    assert outcome.result.category == TicketCategory.API_INTEGRATION
    assert outcome.result.priority == TicketPriority.CRITICAL


@pytest.mark.parametrize(
    "bad_response",
    [
        "I think this is a payments issue.",  # not JSON
        {**VALID_CLASSIFICATION, "category": "Billing"},  # unknown category
        {**VALID_CLASSIFICATION, "priority": "URGENT"},  # unknown priority
        {**VALID_CLASSIFICATION, "confidence": 7},  # out of range
        {"category": "Payments"},  # missing fields
    ],
)
def test_invalid_llm_output_falls_back(fake_llm, bad_response):
    fake_llm(bad_response)
    outcome = classification_service.classify("Charged twice", "My credit card was charged twice.")
    assert outcome.source == AISource.FALLBACK
    assert outcome.metadata == {"fallback_reason": "llm_invalid_output"}
    assert outcome.result.category == TicketCategory.PAYMENTS  # produced by the rules, still valid


def test_llm_timeout_falls_back(failing_llm):
    failing_llm(httpx.ReadTimeout("timed out"))
    outcome = classification_service.classify("Charged twice", "My credit card was charged twice.")
    assert outcome.source == AISource.FALLBACK
    assert outcome.metadata == {"fallback_reason": "llm_timeout"}


def test_llm_generic_failure_falls_back(failing_llm):
    failing_llm(RuntimeError("connection refused"))
    outcome = classification_service.classify("Charged twice", "My credit card was charged twice.")
    assert outcome.metadata == {"fallback_reason": "llm_error"}


def test_classification_schema_rejects_bad_values():
    with pytest.raises(ValidationError):
        ClassificationResult(category="Payments", priority="HIGH", underlying_issue="x" * 5, explanation="ok ok", confidence=1.5)
    with pytest.raises(ValidationError):
        ClassificationResult(category="Nope", priority="HIGH", underlying_issue="x" * 5, explanation="ok ok", confidence=0.5)


def test_llm_classification_is_persisted_on_ticket(client, db, knowledge_base, fake_llm):
    fake_llm(VALID_CLASSIFICATION, VALID_RESOLUTION)
    ticket = create_ticket(client, PAYMENT_TICKET)

    detail = client.get(f"/api/v1/tickets/{ticket['id']}").json()
    assert detail["category"] == "Payments"
    assert detail["priority"] == "HIGH"
    assert detail["ai_classification"]["source"] == "llm"
    assert detail["ai_classification"]["confidence"] == 0.93
    assert detail["latest_classification"]["underlying_issue"] == VALID_CLASSIFICATION["underlying_issue"]

    rows = db.query(TicketClassification).all()
    assert len(rows) == 1
    assert rows[0].source == "llm" and rows[0].model_name == "gpt-4o-mini"


def test_invalid_llm_output_never_reaches_database(client, db, knowledge_base, fake_llm):
    fake_llm({"category": "DROP TABLE", "priority": "???", "confidence": "high"}, "garbage")
    ticket = create_ticket(client, PAYMENT_TICKET)

    detail = client.get(f"/api/v1/tickets/{ticket['id']}").json()
    assert detail["status"] == "PENDING_REVIEW"
    assert detail["category"] == "Payments"
    assert detail["priority"] in {"LOW", "MEDIUM", "HIGH", "CRITICAL"}
    row = db.query(TicketClassification).one()
    assert row.source == "fallback"
    assert row.ai_metadata == {"fallback_reason": "llm_invalid_output"}
    assert detail["latest_suggestion"]["is_fallback"] is True
