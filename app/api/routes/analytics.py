from fastapi import APIRouter, Depends
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.core.enums import ReviewDecision, TicketCategory, TicketPriority, TicketStatus, values
from app.db.database import get_db
from app.db.models import AISuggestion, ReviewAction, Ticket, TicketClassification
from app.repositories import knowledge_repository, ticket_repository

router = APIRouter(prefix="/api/v1/analytics", tags=["Analytics"])
UNCATEGORIZED = "Uncategorized"


class Overview(BaseModel):
    total_tickets: int
    by_status: dict[str, int]
    pending_review: int
    resolved: int
    unassigned: int
    average_ai_confidence: float | None
    classifications_by_source: dict[str, int]
    suggestions_by_source: dict[str, int]
    reviews_approved: int
    reviews_rejected: int
    approval_rate: float | None
    approved_with_edits: int
    average_resolution_hours: float | None
    knowledge_documents: int
    knowledge_chunks: int


class Bucket(BaseModel):
    name: str
    count: int
    percentage: float


class Breakdown(BaseModel):
    total: int
    items: list[Bucket]


def _breakdown(counts: dict, names: list[str]) -> Breakdown:
    total = sum(counts.values())
    return Breakdown(
        total=total,
        items=[
            Bucket(
                name=name,
                count=counts.get(name, 0),
                percentage=round(100 * counts.get(name, 0) / total, 2) if total else 0.0,
            )
            for name in names
        ],
    )


@router.get("/overview", response_model=Overview)
def overview(db: Session = Depends(get_db)):
    status_counts = ticket_repository.count_by(db, Ticket.status)
    by_status = {name: status_counts.get(name, 0) for name in values(TicketStatus)}
    decisions = ticket_repository.count_by(db, ReviewAction.decision)
    approved = decisions.get(ReviewDecision.APPROVED.value, 0)
    rejected = decisions.get(ReviewDecision.REJECTED.value, 0)
    resolved = ticket_repository.resolved_tickets(db)
    durations = [(t.resolved_at - t.created_at).total_seconds() / 3600 for t in resolved if t.resolved_at]
    edited = ticket_repository.count_by(db, ReviewAction.response_modified)
    agents = ticket_repository.count_by(db, Ticket.assigned_agent)
    return Overview(
        total_tickets=sum(by_status.values()),
        by_status=by_status,
        pending_review=by_status[TicketStatus.PENDING_REVIEW.value],
        resolved=by_status[TicketStatus.RESOLVED.value],
        unassigned=agents.get(None, 0),
        average_ai_confidence=ticket_repository.average_confidence(db),
        classifications_by_source=ticket_repository.count_by(db, TicketClassification.source),
        suggestions_by_source=ticket_repository.count_by(db, AISuggestion.source),
        reviews_approved=approved,
        reviews_rejected=rejected,
        approval_rate=round(approved / (approved + rejected), 4) if approved + rejected else None,
        approved_with_edits=edited.get(True, 0),
        average_resolution_hours=round(sum(durations) / len(durations), 4) if durations else None,
        knowledge_documents=knowledge_repository.count_documents(db),
        knowledge_chunks=knowledge_repository.count_chunks(db),
    )


@router.get("/categories", response_model=Breakdown)
def categories(db: Session = Depends(get_db)):
    counts = {key or UNCATEGORIZED: count for key, count in ticket_repository.count_by(db, Ticket.category).items()}
    return _breakdown(counts, values(TicketCategory) + [UNCATEGORIZED])


@router.get("/priorities", response_model=Breakdown)
def priorities(db: Session = Depends(get_db)):
    return _breakdown(ticket_repository.count_by(db, Ticket.priority), values(TicketPriority))
