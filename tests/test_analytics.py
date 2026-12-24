from tests.conftest import LOGIN_TICKET, PAYMENT_TICKET, create_ticket

API_TICKET = {
    "title": "Webhook endpoint returns 401",
    "description": "Our API integration fails: every webhook call gets a 401 with a valid api key. This is urgent.",
}


def test_overview_on_empty_database(client):
    body = client.get("/api/v1/analytics/overview").json()
    assert body["total_tickets"] == 0
    assert body["by_status"] == {
        "OPEN": 0, "AI_ANALYZED": 0, "PENDING_REVIEW": 0, "APPROVED": 0, "RESOLVED": 0, "REJECTED": 0,
    }
    assert body["average_ai_confidence"] is None
    assert body["approval_rate"] is None
    assert body["average_resolution_hours"] is None


def test_overview_counts_workflow_states(client, knowledge_base):
    first = create_ticket(client, LOGIN_TICKET)
    second = create_ticket(client, PAYMENT_TICKET)
    create_ticket(client, API_TICKET)
    client.patch(f"/api/v1/tickets/{first['id']}", json={"assigned_agent": "alice"})
    client.post(f"/api/v1/tickets/{first['id']}/approve", json={"reviewer": "alice", "final_response": "Edited final answer for the customer."})
    client.post(f"/api/v1/tickets/{first['id']}/resolve", json={"reviewer": "alice"})
    client.post(f"/api/v1/tickets/{second['id']}/reject", json={"reviewer": "bob", "comments": "Not applicable"})

    body = client.get("/api/v1/analytics/overview").json()
    assert body["total_tickets"] == 3
    assert body["by_status"]["RESOLVED"] == 1
    assert body["by_status"]["REJECTED"] == 1
    assert body["by_status"]["PENDING_REVIEW"] == 1
    assert body["resolved"] == 1 and body["pending_review"] == 1
    assert body["unassigned"] == 2
    assert body["reviews_approved"] == 1 and body["reviews_rejected"] == 1
    assert body["approval_rate"] == 0.5
    assert body["approved_with_edits"] == 1
    assert body["classifications_by_source"] == {"fallback": 3}
    assert body["suggestions_by_source"] == {"fallback": 3}
    assert 0 < body["average_ai_confidence"] <= 1
    assert body["average_resolution_hours"] is not None and body["average_resolution_hours"] >= 0
    assert body["knowledge_documents"] == 6
    assert body["knowledge_chunks"] > 6


def test_category_breakdown(client, knowledge_base):
    create_ticket(client, LOGIN_TICKET)
    create_ticket(client, PAYMENT_TICKET)
    create_ticket(client, {**PAYMENT_TICKET, "title": "Refund for a declined card payment"})

    body = client.get("/api/v1/analytics/categories").json()
    counts = {item["name"]: item["count"] for item in body["items"]}
    assert body["total"] == 3
    assert counts["Payments"] == 2
    assert counts["Authentication"] == 1
    assert counts["Banking Services"] == 0
    assert set(counts) == {
        "Authentication", "Banking Services", "Payments", "Account Management",
        "Technical Issues", "API Integration", "General Support", "Uncategorized",
    }
    percentages = {item["name"]: item["percentage"] for item in body["items"]}
    assert percentages["Payments"] == 66.67


def test_priority_breakdown(client):
    create_ticket(client, {"title": "Fraud alert", "description": "There is an unauthorized transaction on my card."})
    create_ticket(client, {"title": "Statement question", "description": "Just a question: how do I export a statement?"})

    body = client.get("/api/v1/analytics/priorities").json()
    counts = {item["name"]: item["count"] for item in body["items"]}
    assert counts == {"LOW": 1, "MEDIUM": 0, "HIGH": 0, "CRITICAL": 1}
    assert body["total"] == 2
