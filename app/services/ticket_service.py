"""Ticket CRUD, assignment, manual status changes and history."""
import uuid

from sqlalchemy.orm import Session

from app.core.enums import TicketPriority, TicketStatus
from app.core.exceptions import BadRequestError, InvalidStatusTransitionError, NotFoundError
from app.db.models import Ticket, TicketHistory
from app.repositories import ticket_repository
from app.schemas.tickets import TicketCreate, TicketUpdate

# Forward transitions are owned by the AI pipeline and the review endpoints:
#   OPEN -> AI_ANALYZED -> PENDING_REVIEW -> APPROVED -> RESOLVED
#                                         -> REJECTED -> (re-analyze) -> AI_ANALYZED ...
# The only manual status change (PATCH) is reopening a ticket.
PIPELINE_ENTRY_STATUSES = {
    TicketStatus.OPEN.value,
    TicketStatus.AI_ANALYZED.value,
    TicketStatus.PENDING_REVIEW.value,
    TicketStatus.REJECTED.value,
}


def get_ticket_or_404(session: Session, ticket_id: uuid.UUID, for_update: bool = False) -> Ticket:
    ticket = ticket_repository.get_ticket(session, ticket_id, for_update=for_update)
    if ticket is None:
        raise NotFoundError(f"Ticket {ticket_id} not found")
    return ticket


def create_ticket(session: Session, payload: TicketCreate, actor: str = "api") -> Ticket:
    ticket = Ticket(
        title=payload.title,
        description=payload.description,
        category=payload.category.value if payload.category else None,
        priority=(payload.priority or TicketPriority.MEDIUM).value,
        status=TicketStatus.OPEN.value,
        assigned_agent=payload.assigned_agent,
    )
    session.add(ticket)
    session.flush()
    ticket_repository.add_history(
        session, ticket.id, "TICKET_CREATED", actor, to_status=ticket.status, details={"title": ticket.title}
    )
    session.commit()
    return ticket


def update_ticket(session: Session, ticket_id: uuid.UUID, payload: TicketUpdate) -> Ticket:
    ticket = get_ticket_or_404(session, ticket_id, for_update=True)
    fields = payload.model_fields_set - {"updated_by"}
    if not fields:
        raise BadRequestError("No fields to update were provided")
    for required in ("title", "description", "category", "priority", "status"):
        if required in fields and getattr(payload, required) is None:
            raise BadRequestError(f"'{required}' cannot be null")

    actor = payload.updated_by
    changes: dict[str, dict] = {}

    def _set(attribute: str, new_value) -> None:
        old_value = getattr(ticket, attribute)
        if old_value != new_value:
            changes[attribute] = {"from": old_value, "to": new_value}
            setattr(ticket, attribute, new_value)

    if "title" in fields:
        _set("title", payload.title)
    if "description" in fields:
        _set("description", payload.description)
    if "category" in fields:
        _set("category", payload.category.value)
    if "priority" in fields:
        _set("priority", payload.priority.value)

    if "assigned_agent" in fields:
        new_agent = payload.assigned_agent or None
        if ticket.assigned_agent != new_agent:
            ticket_repository.add_history(
                session,
                ticket.id,
                "AGENT_ASSIGNED" if new_agent else "AGENT_UNASSIGNED",
                actor,
                details={"from": ticket.assigned_agent, "to": new_agent},
            )
            ticket.assigned_agent = new_agent

    if "status" in fields and payload.status.value != ticket.status:
        target = payload.status.value
        if target != TicketStatus.OPEN.value:
            raise InvalidStatusTransitionError(
                f"Status cannot be set to {target} manually. Use the analyze, approve, reject and resolve "
                "endpoints; PATCH can only reopen a ticket (status OPEN).",
                details={"from": ticket.status, "to": target},
            )
        previous = ticket.status
        superseded = ticket_repository.supersede_pending_suggestions(session, ticket.id)
        ticket.status = target
        ticket.final_resolution = None
        ticket.resolved_at = None
        ticket_repository.add_history(
            session,
            ticket.id,
            "TICKET_REOPENED",
            actor,
            from_status=previous,
            to_status=target,
            details={"superseded_suggestions": superseded},
        )

    if changes:
        ticket_repository.add_history(session, ticket.id, "TICKET_UPDATED", actor, details={"changes": changes})
    session.commit()
    return ticket


def get_history(session: Session, ticket_id: uuid.UUID) -> list[TicketHistory]:
    get_ticket_or_404(session, ticket_id)
    return ticket_repository.list_history(session, ticket_id)
