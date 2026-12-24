"""Persistence for tickets, AI artefacts, reviews, history and analytics."""
import uuid
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.enums import SuggestionStatus
from app.db.models import AISuggestion, ReviewAction, Ticket, TicketClassification, TicketHistory


def get_ticket(session: Session, ticket_id: uuid.UUID, for_update: bool = False) -> Ticket | None:
    stmt = select(Ticket).where(Ticket.id == ticket_id)
    if for_update:
        # Row lock on PostgreSQL (ignored by SQLite); re-reads the row instead of using the cache.
        stmt = stmt.with_for_update().execution_options(populate_existing=True)
    return session.scalar(stmt)


def list_tickets(
    session: Session,
    *,
    status: str | None = None,
    category: str | None = None,
    priority: str | None = None,
    assigned_agent: str | None = None,
    limit: int = 50,
    offset: int = 0,
) -> tuple[list[Ticket], int]:
    conditions = []
    if status:
        conditions.append(Ticket.status == status)
    if category:
        conditions.append(Ticket.category == category)
    if priority:
        conditions.append(Ticket.priority == priority)
    if assigned_agent:
        conditions.append(Ticket.assigned_agent == assigned_agent)
    total = session.scalar(select(func.count()).select_from(Ticket).where(*conditions)) or 0
    items = session.scalars(
        select(Ticket).where(*conditions).order_by(Ticket.created_at.desc(), Ticket.id).limit(limit).offset(offset)
    )
    return list(items), total


def add_history(
    session: Session,
    ticket_id: uuid.UUID,
    event_type: str,
    actor: str,
    *,
    from_status: str | None = None,
    to_status: str | None = None,
    details: dict[str, Any] | None = None,
) -> TicketHistory:
    entry = TicketHistory(
        ticket_id=ticket_id,
        event_type=event_type,
        actor=actor,
        from_status=from_status,
        to_status=to_status,
        details=details or {},
    )
    session.add(entry)
    return entry


def list_history(session: Session, ticket_id: uuid.UUID) -> list[TicketHistory]:
    return list(
        session.scalars(
            select(TicketHistory).where(TicketHistory.ticket_id == ticket_id).order_by(TicketHistory.created_at)
        )
    )


def latest_classification(session: Session, ticket_id: uuid.UUID) -> TicketClassification | None:
    return session.scalar(
        select(TicketClassification)
        .where(TicketClassification.ticket_id == ticket_id)
        .order_by(TicketClassification.created_at.desc())
        .limit(1)
    )


def latest_suggestion(session: Session, ticket_id: uuid.UUID, status: str | None = None) -> AISuggestion | None:
    stmt = select(AISuggestion).where(AISuggestion.ticket_id == ticket_id)
    if status:
        stmt = stmt.where(AISuggestion.status == status)
    return session.scalar(stmt.order_by(AISuggestion.created_at.desc()).limit(1))


def supersede_pending_suggestions(session: Session, ticket_id: uuid.UUID) -> int:
    pending = session.scalars(
        select(AISuggestion).where(
            AISuggestion.ticket_id == ticket_id, AISuggestion.status == SuggestionStatus.PENDING_REVIEW.value
        )
    ).all()
    for suggestion in pending:
        suggestion.status = SuggestionStatus.SUPERSEDED.value
    return len(pending)


def latest_review(session: Session, ticket_id: uuid.UUID, decision: str | None = None) -> ReviewAction | None:
    stmt = select(ReviewAction).where(ReviewAction.ticket_id == ticket_id)
    if decision:
        stmt = stmt.where(ReviewAction.decision == decision)
    return session.scalar(stmt.order_by(ReviewAction.created_at.desc()).limit(1))


# ---- analytics -------------------------------------------------------------------------


def count_by(session: Session, column) -> dict[str | None, int]:
    rows = session.execute(select(column, func.count()).group_by(column)).all()
    return {key: count for key, count in rows}


def average_confidence(session: Session) -> float | None:
    value = session.scalar(select(func.avg(TicketClassification.confidence)))
    return round(float(value), 4) if value is not None else None


def resolved_tickets(session: Session) -> list[Ticket]:
    return list(session.scalars(select(Ticket).where(Ticket.resolved_at.is_not(None))))
