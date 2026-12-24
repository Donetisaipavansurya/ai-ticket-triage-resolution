import uuid

from tests.conftest import LOGIN_TICKET, PAYMENT_TICKET, create_ticket


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["database"] == "ok"
    assert body["ai_mode"] == "fallback"


def test_create_ticket_returns_open_ticket(client):
    ticket = create_ticket(client)
    assert uuid.UUID(ticket["id"])
    assert ticket["title"] == LOGIN_TICKET["title"]
    assert ticket["status"] == "OPEN"  # analysis runs after the response is sent
    assert ticket["priority"] == "MEDIUM"
    assert ticket["assigned_agent"] is None


def test_created_ticket_is_processed_in_background(client, knowledge_base):
    ticket = create_ticket(client)
    detail = client.get(f"/api/v1/tickets/{ticket['id']}").json()
    assert detail["status"] == "PENDING_REVIEW"
    assert detail["category"] == "Authentication"
    assert detail["ai_classification"]["category"] == "Authentication"
    assert detail["latest_classification"]["source"] == "fallback"
    assert detail["latest_suggestion"]["status"] == "PENDING_REVIEW"


def test_get_ticket_by_id_and_404(client):
    ticket = create_ticket(client)
    assert client.get(f"/api/v1/tickets/{ticket['id']}").json()["id"] == ticket["id"]

    missing = client.get(f"/api/v1/tickets/{uuid.uuid4()}")
    assert missing.status_code == 404
    assert missing.json()["error"]["code"] == "not_found"


def test_list_tickets_with_filters_and_pagination(client):
    create_ticket(client, LOGIN_TICKET)
    create_ticket(client, PAYMENT_TICKET)

    everything = client.get("/api/v1/tickets").json()
    assert everything["total"] == 2 and len(everything["items"]) == 2

    payments = client.get("/api/v1/tickets", params={"category": "Payments"}).json()
    assert payments["total"] == 1
    assert payments["items"][0]["title"] == PAYMENT_TICKET["title"]

    page = client.get("/api/v1/tickets", params={"limit": 1, "offset": 1}).json()
    assert page["total"] == 2 and len(page["items"]) == 1


def test_update_ticket_fields_and_assign_agent(client):
    ticket = create_ticket(client)
    response = client.patch(
        f"/api/v1/tickets/{ticket['id']}",
        json={"title": "Login blocked after reset", "priority": "CRITICAL", "assigned_agent": "alice", "updated_by": "bob"},
    )
    assert response.status_code == 200
    updated = response.json()
    assert updated["title"] == "Login blocked after reset"
    assert updated["priority"] == "CRITICAL"
    assert updated["assigned_agent"] == "alice"

    unassigned = client.patch(f"/api/v1/tickets/{ticket['id']}", json={"assigned_agent": ""}).json()
    assert unassigned["assigned_agent"] is None


def test_history_records_events_in_order(client):
    ticket = create_ticket(client)
    client.patch(f"/api/v1/tickets/{ticket['id']}", json={"assigned_agent": "alice", "updated_by": "lead"})
    history = client.get(f"/api/v1/tickets/{ticket['id']}/history").json()
    events = [entry["event_type"] for entry in history]
    assert events == ["TICKET_CREATED", "AI_CLASSIFIED", "AI_SUGGESTION_GENERATED", "AGENT_ASSIGNED"]
    assert history[1]["from_status"] == "OPEN" and history[1]["to_status"] == "AI_ANALYZED"
    assert history[2]["to_status"] == "PENDING_REVIEW"
    assert history[3]["actor"] == "lead"
    assert history[3]["details"] == {"from": None, "to": "alice"}


def test_manual_status_change_is_limited_to_reopening(client):
    ticket = create_ticket(client)
    for forbidden in ("RESOLVED", "APPROVED", "AI_ANALYZED", "REJECTED"):
        response = client.patch(f"/api/v1/tickets/{ticket['id']}", json={"status": forbidden})
        assert response.status_code == 409, forbidden
        assert response.json()["error"]["code"] == "invalid_status_transition"

    reopened = client.patch(f"/api/v1/tickets/{ticket['id']}", json={"status": "OPEN"})
    assert reopened.status_code == 200
    assert reopened.json()["status"] == "OPEN"
    suggestion = client.get(f"/api/v1/tickets/{ticket['id']}/ai-suggestion").json()["suggestion"]
    assert suggestion["status"] == "SUPERSEDED"


def test_invalid_requests_are_rejected(client):
    cases = [
        {"title": "ok title"},  # description missing
        {"title": "x", "description": "long enough description"},  # title too short
        {"title": "ok title", "description": "short"},  # description too short
        {"title": "ok title", "description": "long enough description", "priority": "URGENT"},
        {"title": "ok title", "description": "long enough description", "category": "Billing"},
        {"title": "ok title", "description": "long enough description", "status": "RESOLVED"},  # unknown field
    ]
    for payload in cases:
        response = client.post("/api/v1/tickets", json=payload)
        assert response.status_code == 422, payload
        assert response.json()["error"]["code"] == "validation_error"
    assert client.get("/api/v1/tickets").json()["total"] == 0

    assert client.get("/api/v1/tickets/not-a-uuid").status_code == 422
    ticket = create_ticket(client)
    assert client.patch(f"/api/v1/tickets/{ticket['id']}", json={}).status_code == 422
    assert client.patch(f"/api/v1/tickets/{ticket['id']}", json={"priority": None}).status_code == 422


def test_error_responses_carry_request_id(client):
    response = client.get(f"/api/v1/tickets/{uuid.uuid4()}", headers={"X-Request-ID": "trace-123"})
    assert response.headers["X-Request-ID"] == "trace-123"
    assert response.json()["error"]["request_id"] == "trace-123"

    generated = client.get("/health").headers["X-Request-ID"]
    assert len(generated) == 32


def test_unexpected_errors_return_500_without_internals(monkeypatch):
    from fastapi.testclient import TestClient

    from app.main import app
    from app.repositories import ticket_repository

    def boom(*args, **kwargs):
        raise RuntimeError("secret internal detail sk-abcdefghijklmnop")

    monkeypatch.setattr(ticket_repository, "list_tickets", boom)
    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.get("/api/v1/tickets")
    assert response.status_code == 500
    assert response.json()["error"]["code"] == "internal_error"
    assert "secret" not in response.text


def test_log_redaction_hides_secrets():
    from app.core.logging import redact

    line = redact(
        'key sk-abcdefghijklmnop1234 Authorization: Bearer abcdefghij1234 '
        'postgresql+psycopg://triage:hunter2@db:5432/triage api_key=topsecretvalue',
        extra_secrets=("my-custom-llm-key",),
    )
    for secret in ("sk-abcdefghijklmnop1234", "abcdefghij1234", "hunter2", "topsecretvalue"):
        assert secret not in line
    assert redact("uses my-custom-llm-key here", ("my-custom-llm-key",)) == "uses ***REDACTED*** here"
