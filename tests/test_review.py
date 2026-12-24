import uuid

import pytest

from app.db.models import ReviewAction
from tests.conftest import PAYMENT_TICKET, create_ticket

EDITED = "Hello, one of the two charges is a pending authorisation and will drop off within 7 business days."


@pytest.fixture
def pending_ticket(client, knowledge_base):
    ticket = create_ticket(client, PAYMENT_TICKET)
    detail = client.get(f"/api/v1/tickets/{ticket['id']}").json()
    assert detail["status"] == "PENDING_REVIEW"
    return detail


def _url(ticket, action):
    return f"/api/v1/tickets/{ticket['id']}/{action}"


def test_approve_ai_suggestion_unchanged(client, db, pending_ticket):
    ai_text = pending_ticket["latest_suggestion"]["resolution_text"]
    response = client.post(_url(pending_ticket, "approve"), json={"reviewer": "alice", "comments": "Looks right"})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["ticket"]["status"] == "APPROVED"
    assert body["ticket"]["final_resolution"] == ai_text
    assert body["review"]["decision"] == "APPROVED"
    assert body["review"]["reviewer"] == "alice"
    assert body["review"]["comments"] == "Looks right"
    assert body["review"]["ai_response"] == ai_text
    assert body["review"]["final_response"] == ai_text
    assert body["review"]["response_modified"] is False
    assert body["review"]["created_at"]

    suggestion = client.get(_url(pending_ticket, "ai-suggestion")).json()["suggestion"]
    assert suggestion["status"] == "APPROVED"
    assert db.query(ReviewAction).count() == 1


def test_approve_with_modified_response_keeps_both_versions(client, pending_ticket):
    ai_text = pending_ticket["latest_suggestion"]["resolution_text"]
    body = client.post(_url(pending_ticket, "approve"), json={"reviewer": "alice", "final_response": EDITED}).json()
    assert body["ticket"]["final_resolution"] == EDITED
    assert body["review"]["ai_response"] == ai_text
    assert body["review"]["final_response"] == EDITED
    assert body["review"]["response_modified"] is True


def test_reject_requires_comment_and_moves_to_rejected(client, pending_ticket):
    assert client.post(_url(pending_ticket, "reject"), json={"reviewer": "bob"}).status_code == 422

    response = client.post(_url(pending_ticket, "reject"), json={"reviewer": "bob", "comments": "Wrong procedure"})
    assert response.status_code == 200
    body = response.json()
    assert body["ticket"]["status"] == "REJECTED"
    assert body["ticket"]["final_resolution"] is None
    assert body["review"]["decision"] == "REJECTED"
    assert body["review"]["final_response"] is None
    assert client.get(_url(pending_ticket, "ai-suggestion")).json()["suggestion"]["status"] == "REJECTED"


def test_rejected_ticket_can_be_reworked(client, pending_ticket):
    client.post(_url(pending_ticket, "reject"), json={"reviewer": "bob", "comments": "Wrong procedure"})
    assert client.post(_url(pending_ticket, "resolve"), json={"reviewer": "bob"}).status_code == 409
    assert client.post(_url(pending_ticket, "approve"), json={"reviewer": "bob"}).status_code == 409

    rework = client.post(_url(pending_ticket, "analyze"), params={"wait": "true"})
    assert rework.status_code == 200
    assert rework.json()["ticket_status"] == "PENDING_REVIEW"
    assert rework.json()["suggestion"]["id"] != pending_ticket["latest_suggestion"]["id"]
    assert client.post(_url(pending_ticket, "approve"), json={"reviewer": "bob"}).status_code == 200


def test_resolve_only_after_approval(client, pending_ticket):
    early = client.post(_url(pending_ticket, "resolve"), json={"reviewer": "alice"})
    assert early.status_code == 409
    assert early.json()["error"]["code"] == "invalid_status_transition"
    assert client.get(f"/api/v1/tickets/{pending_ticket['id']}").json()["status"] == "PENDING_REVIEW"

    client.post(_url(pending_ticket, "approve"), json={"reviewer": "alice", "final_response": EDITED})
    response = client.post(_url(pending_ticket, "resolve"), json={"reviewer": "alice", "comments": "Sent to customer"})
    assert response.status_code == 200
    body = response.json()
    assert body["ticket"]["status"] == "RESOLVED"
    assert body["ticket"]["final_resolution"] == EDITED
    assert body["ticket"]["resolved_at"] is not None
    assert body["review"]["decision"] == "RESOLVED"
    assert body["review"]["final_response"] == EDITED


def test_resolve_can_submit_a_final_edit(client, pending_ticket):
    client.post(_url(pending_ticket, "approve"), json={"reviewer": "alice"})
    final = "Final wording sent to the customer after a phone call about the duplicate charge."
    body = client.post(_url(pending_ticket, "resolve"), json={"reviewer": "carol", "final_response": final}).json()
    assert body["ticket"]["final_resolution"] == final
    assert body["review"]["response_modified"] is True
    assert body["review"]["ai_response"] == pending_ticket["latest_suggestion"]["resolution_text"]


def test_closed_tickets_reject_further_review_and_analysis(client, pending_ticket):
    client.post(_url(pending_ticket, "approve"), json={"reviewer": "alice"})
    assert client.post(_url(pending_ticket, "approve"), json={"reviewer": "alice"}).status_code == 409
    assert client.post(_url(pending_ticket, "reject"), json={"reviewer": "a", "comments": "too late"}).status_code == 409
    assert client.post(_url(pending_ticket, "analyze")).status_code == 409

    client.post(_url(pending_ticket, "resolve"), json={"reviewer": "alice"})
    assert client.post(_url(pending_ticket, "resolve"), json={"reviewer": "alice"}).status_code == 409
    assert client.post(_url(pending_ticket, "analyze"), params={"wait": "true"}).status_code == 409
    assert client.get(f"/api/v1/tickets/{pending_ticket['id']}").json()["status"] == "RESOLVED"


def test_ungrounded_suggestion_needs_a_human_written_response(client):
    ticket = create_ticket(client, PAYMENT_TICKET)  # empty knowledge base -> nothing to ground on
    detail = client.get(f"/api/v1/tickets/{ticket['id']}").json()
    assert detail["status"] == "PENDING_REVIEW"
    assert detail["latest_suggestion"]["grounded"] is False

    refused = client.post(_url(ticket, "approve"), json={"reviewer": "alice"})
    assert refused.status_code == 422
    assert client.get(f"/api/v1/tickets/{ticket['id']}").json()["status"] == "PENDING_REVIEW"

    accepted = client.post(_url(ticket, "approve"), json={"reviewer": "alice", "final_response": EDITED})
    assert accepted.status_code == 200
    assert accepted.json()["ticket"]["final_resolution"] == EDITED


def test_review_audit_trail(client, db, pending_ticket):
    client.post(_url(pending_ticket, "reject"), json={"reviewer": "bob", "comments": "Wrong procedure"})
    client.post(_url(pending_ticket, "analyze"), params={"wait": "true"})
    client.post(_url(pending_ticket, "approve"), json={"reviewer": "alice", "final_response": EDITED})
    client.post(_url(pending_ticket, "resolve"), json={"reviewer": "alice"})

    reviews = db.query(ReviewAction).order_by(ReviewAction.created_at).all()
    assert [(r.reviewer, r.decision) for r in reviews] == [
        ("bob", "REJECTED"), ("alice", "APPROVED"), ("alice", "RESOLVED"),
    ]
    history = client.get(f"/api/v1/tickets/{pending_ticket['id']}/history").json()
    transitions = [(h["event_type"], h["from_status"], h["to_status"]) for h in history]
    assert transitions == [
        ("TICKET_CREATED", None, "OPEN"),
        ("AI_CLASSIFIED", "OPEN", "AI_ANALYZED"),
        ("AI_SUGGESTION_GENERATED", "AI_ANALYZED", "PENDING_REVIEW"),
        ("REVIEW_REJECTED", "PENDING_REVIEW", "REJECTED"),
        ("AI_CLASSIFIED", "REJECTED", "AI_ANALYZED"),
        ("AI_SUGGESTION_GENERATED", "AI_ANALYZED", "PENDING_REVIEW"),
        ("REVIEW_APPROVED", "PENDING_REVIEW", "APPROVED"),
        ("TICKET_RESOLVED", "APPROVED", "RESOLVED"),
    ]
    assert history[3]["actor"] == "bob" and history[6]["actor"] == "alice"


def test_review_validation_and_missing_ticket(client, pending_ticket):
    assert client.post(_url(pending_ticket, "approve"), json={}).status_code == 422
    assert client.post(_url(pending_ticket, "approve"), json={"reviewer": "  "}).status_code == 422
    assert client.post(_url(pending_ticket, "approve"), json={"reviewer": "a", "final_response": "short"}).status_code == 422
    assert client.post(f"/api/v1/tickets/{uuid.uuid4()}/approve", json={"reviewer": "alice"}).status_code == 404
    assert client.get(f"/api/v1/tickets/{pending_ticket['id']}").json()["status"] == "PENDING_REVIEW"


def test_resolved_ticket_can_be_reopened_and_reanalyzed(client, pending_ticket):
    client.post(_url(pending_ticket, "approve"), json={"reviewer": "alice"})
    client.post(_url(pending_ticket, "resolve"), json={"reviewer": "alice"})
    reopened = client.patch(f"/api/v1/tickets/{pending_ticket['id']}", json={"status": "OPEN", "updated_by": "lead"}).json()
    assert reopened["status"] == "OPEN"
    assert reopened["final_resolution"] is None and reopened["resolved_at"] is None
    assert client.post(_url(pending_ticket, "analyze"), params={"wait": "true"}).status_code == 200
