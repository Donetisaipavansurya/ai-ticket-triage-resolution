"""Human-in-the-loop review: approve, reject, resolve. Every action is audited."""
import uuid

from sqlalchemy.orm import Session

from app.core.enums import ReviewDecision, SuggestionStatus, TicketStatus
from app.core.exceptions import BadRequestError, ConflictError, InvalidStatusTransitionError
from app.db.models import ReviewAction, Ticket, utcnow
from app.repositories import ticket_repository
from app.schemas.review import ApproveRequest, RejectRequest, ResolveRequest
from app.services.ticket_service import get_ticket_or_404


def _require_status(ticket: Ticket, expected: TicketStatus, action: str) -> None:
    if ticket.status != expected.value:
        raise InvalidStatusTransitionError(
            f"Cannot {action} a ticket in status {ticket.status}; it must be {expected.value}.",
            details={"status": ticket.status, "required": expected.value},
        )


def approve(session: Session, ticket_id: uuid.UUID, payload: ApproveRequest) -> tuple[Ticket, ReviewAction]:
    ticket = get_ticket_or_404(session, ticket_id, for_update=True)
    _require_status(ticket, TicketStatus.PENDING_REVIEW, "approve")
    suggestion = ticket_repository.latest_suggestion(session, ticket.id, SuggestionStatus.PENDING_REVIEW.value)
    if suggestion is None:
        raise ConflictError("Ticket has no AI suggestion awaiting review")

    modified = payload.final_response is not None and payload.final_response != suggestion.resolution_text
    if not suggestion.grounded and not modified:
        raise BadRequestError(
            "This suggestion is not backed by documentation and cannot be approved as written. "
            "Provide your own resolution in 'final_response'."
        )
    final_response = payload.final_response if modified else suggestion.resolution_text

    suggestion.status = SuggestionStatus.APPROVED.value
    previous = ticket.status
    ticket.status = TicketStatus.APPROVED.value
    ticket.final_resolution = final_response
    review = ReviewAction(
        ticket_id=ticket.id,
        suggestion_id=suggestion.id,
        reviewer=payload.reviewer,
        decision=ReviewDecision.APPROVED.value,
        comments=payload.comments,
        ai_response=suggestion.resolution_text,
        final_response=final_response,
        response_modified=modified,
    )
    session.add(review)
    ticket_repository.add_history(
        session,
        ticket.id,
        "REVIEW_APPROVED",
        payload.reviewer,
        from_status=previous,
        to_status=ticket.status,
        details={"suggestion_id": str(suggestion.id), "response_modified": modified},
    )
    session.commit()
    return ticket, review


def reject(session: Session, ticket_id: uuid.UUID, payload: RejectRequest) -> tuple[Ticket, ReviewAction]:
    ticket = get_ticket_or_404(session, ticket_id, for_update=True)
    _require_status(ticket, TicketStatus.PENDING_REVIEW, "reject")
    suggestion = ticket_repository.latest_suggestion(session, ticket.id, SuggestionStatus.PENDING_REVIEW.value)
    if suggestion is None:
        raise ConflictError("Ticket has no AI suggestion awaiting review")

    suggestion.status = SuggestionStatus.REJECTED.value
    previous = ticket.status
    ticket.status = TicketStatus.REJECTED.value
    review = ReviewAction(
        ticket_id=ticket.id,
        suggestion_id=suggestion.id,
        reviewer=payload.reviewer,
        decision=ReviewDecision.REJECTED.value,
        comments=payload.comments,
        ai_response=suggestion.resolution_text,
        final_response=None,
        response_modified=False,
    )
    session.add(review)
    ticket_repository.add_history(
        session,
        ticket.id,
        "REVIEW_REJECTED",
        payload.reviewer,
        from_status=previous,
        to_status=ticket.status,
        details={"suggestion_id": str(suggestion.id)},
    )
    session.commit()
    return ticket, review


def resolve(session: Session, ticket_id: uuid.UUID, payload: ResolveRequest) -> tuple[Ticket, ReviewAction]:
    """Only a ticket whose response a human approved can become RESOLVED."""
    ticket = get_ticket_or_404(session, ticket_id, for_update=True)
    _require_status(ticket, TicketStatus.APPROVED, "resolve")
    approved = ticket_repository.latest_suggestion(session, ticket.id, SuggestionStatus.APPROVED.value)
    if approved is None or not ticket.final_resolution:
        raise ConflictError("Ticket has no approved response to resolve with")

    modified = payload.final_response is not None and payload.final_response != ticket.final_resolution
    final_response = payload.final_response if modified else ticket.final_resolution
    previous = ticket.status
    ticket.status = TicketStatus.RESOLVED.value
    ticket.final_resolution = final_response
    ticket.resolved_at = utcnow()
    review = ReviewAction(
        ticket_id=ticket.id,
        suggestion_id=approved.id,
        reviewer=payload.reviewer,
        decision=ReviewDecision.RESOLVED.value,
        comments=payload.comments,
        ai_response=approved.resolution_text,
        final_response=final_response,
        response_modified=modified,
    )
    session.add(review)
    ticket_repository.add_history(
        session,
        ticket.id,
        "TICKET_RESOLVED",
        payload.reviewer,
        from_status=previous,
        to_status=ticket.status,
        details={"suggestion_id": str(approved.id), "response_modified": modified},
    )
    session.commit()
    return ticket, review
