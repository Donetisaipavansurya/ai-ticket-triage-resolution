"""The ticket processing workflow: classify -> retrieve -> suggest -> PENDING_REVIEW."""
import logging
import uuid

from sqlalchemy.orm import Session

from app.core.enums import ReviewDecision, SuggestionStatus, TicketStatus
from app.core.exceptions import AppError, EmbeddingError, InvalidStatusTransitionError, RetrievalError
from app.db.database import session_scope
from app.db.models import AISuggestion, Ticket, TicketClassification
from app.repositories import ticket_repository
from app.services import classification_service, rag_service, resolution_service
from app.services.ticket_service import PIPELINE_ENTRY_STATUSES, get_ticket_or_404

logger = logging.getLogger(__name__)
AI_ACTOR = "ai-pipeline"


def ensure_analyzable(ticket: Ticket) -> None:
    if ticket.status not in PIPELINE_ENTRY_STATUSES:
        raise InvalidStatusTransitionError(
            f"Ticket in status {ticket.status} cannot be analyzed. Reopen it first.",
            details={"status": ticket.status},
        )


def run_triage(session: Session, ticket_id: uuid.UUID) -> AISuggestion:
    """Run the full AI workflow for one ticket and leave it in PENDING_REVIEW.

    LLM and embedding calls happen outside row locks; the ticket row is locked and its
    status re-checked right before each write so a concurrent review is never overwritten.
    """
    ticket = get_ticket_or_404(session, ticket_id)
    ensure_analyzable(ticket)
    title, description = ticket.title, ticket.description
    session.commit()

    # 1. Classification (LLM or deterministic fallback; never raises)
    outcome = classification_service.classify(title, description)
    result = outcome.result

    ticket = get_ticket_or_404(session, ticket_id, for_update=True)
    ensure_analyzable(ticket)
    classification = TicketClassification(
        ticket_id=ticket.id,
        category=result.category.value,
        priority=result.priority.value,
        underlying_issue=result.underlying_issue,
        explanation=result.explanation,
        confidence=result.confidence,
        source=outcome.source.value,
        model_name=outcome.model_name,
        ai_metadata=outcome.metadata,
    )
    session.add(classification)
    session.flush()

    # 2. Priority and category assignment
    previous_status = ticket.status
    ticket.category = result.category.value
    ticket.priority = result.priority.value
    ticket.status = TicketStatus.AI_ANALYZED.value
    ticket.ai_classification = {
        "classification_id": str(classification.id),
        "category": result.category.value,
        "priority": result.priority.value,
        "underlying_issue": result.underlying_issue,
        "explanation": result.explanation,
        "confidence": result.confidence,
        "source": outcome.source.value,
        "model_name": outcome.model_name,
    }
    ticket_repository.add_history(
        session,
        ticket.id,
        "AI_CLASSIFIED",
        AI_ACTOR,
        from_status=previous_status,
        to_status=ticket.status,
        details={
            "category": result.category.value,
            "priority": result.priority.value,
            "confidence": result.confidence,
            "source": outcome.source.value,
        },
    )
    session.commit()

    # 3. Knowledge base retrieval
    retrieval_error = None
    try:
        chunks = rag_service.retrieve(session, f"{title}\n{description}")
    except (RetrievalError, EmbeddingError) as exc:
        logger.error("knowledge retrieval failed; continuing without context", extra={"error_code": exc.code})
        chunks, retrieval_error = [], exc.code
    rejection = ticket_repository.latest_review(session, ticket_id, ReviewDecision.REJECTED.value)
    feedback = rejection.comments if rejection else None
    session.commit()

    # 4. Resolution generation (LLM or labelled fallback; never raises)
    resolution = resolution_service.generate(title, description, result, chunks, reviewer_feedback=feedback)
    if retrieval_error:
        resolution.metadata["retrieval_error"] = retrieval_error

    # 5. Persist the suggestion and hand over to human review
    ticket = get_ticket_or_404(session, ticket_id, for_update=True)
    ensure_analyzable(ticket)
    ticket_repository.supersede_pending_suggestions(session, ticket.id)
    suggestion = AISuggestion(
        ticket_id=ticket.id,
        classification_id=classification.id,
        resolution_text=resolution.resolution_text,
        troubleshooting_steps=resolution.troubleshooting_steps,
        sources=resolution.sources,
        source=resolution.source.value,
        is_fallback=resolution.is_fallback,
        grounded=resolution.grounded,
        model_name=resolution.model_name,
        status=SuggestionStatus.PENDING_REVIEW.value,
        ai_metadata={**resolution.metadata, "retrieved_chunks": len(chunks)},
    )
    session.add(suggestion)
    session.flush()
    previous_status = ticket.status
    ticket.status = TicketStatus.PENDING_REVIEW.value
    ticket_repository.add_history(
        session,
        ticket.id,
        "AI_SUGGESTION_GENERATED",
        AI_ACTOR,
        from_status=previous_status,
        to_status=ticket.status,
        details={
            "suggestion_id": str(suggestion.id),
            "source": resolution.source.value,
            "grounded": resolution.grounded,
            "documents": sorted({ref["document_name"] for ref in resolution.sources}),
        },
    )
    session.commit()
    logger.info(
        "ticket triaged",
        extra={"ticket_id": str(ticket_id), "category": ticket.category, "ai_source": resolution.source.value},
    )
    return suggestion


def run_triage_background(ticket_id: uuid.UUID) -> None:
    """BackgroundTasks entry point: owns its session and never lets an error escape."""
    try:
        with session_scope() as session:
            run_triage(session, ticket_id)
    except Exception as exc:
        code = exc.code if isinstance(exc, AppError) else type(exc).__name__
        logger.exception("background triage failed", extra={"ticket_id": str(ticket_id)})
        try:
            with session_scope() as session:
                if ticket_repository.get_ticket(session, ticket_id) is not None:
                    ticket_repository.add_history(
                        session, ticket_id, "AI_PROCESSING_FAILED", AI_ACTOR, details={"error": code}
                    )
                    session.commit()
        except Exception:
            logger.exception("could not record triage failure", extra={"ticket_id": str(ticket_id)})
