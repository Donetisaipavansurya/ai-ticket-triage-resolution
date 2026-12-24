import uuid

from fastapi import APIRouter, BackgroundTasks, Depends, Query, Response, status
from sqlalchemy.orm import Session

from app.core.exceptions import NotFoundError
from app.db.database import get_db
from app.repositories import ticket_repository
from app.schemas.ai import AISuggestionResponse, AnalyzeAccepted
from app.services import ticket_service, triage_service

router = APIRouter(prefix="/api/v1/tickets", tags=["AI"])


def _suggestion_response(db: Session, ticket_id: uuid.UUID) -> AISuggestionResponse:
    ticket = ticket_service.get_ticket_or_404(db, ticket_id)
    suggestion = ticket_repository.latest_suggestion(db, ticket_id)
    if suggestion is None:
        raise NotFoundError(f"Ticket {ticket_id} has no AI suggestion yet")
    classification = None
    if suggestion.classification_id is not None:
        classification = next(
            (c for c in ticket.classifications if c.id == suggestion.classification_id), None
        )
    return AISuggestionResponse(
        ticket_id=ticket.id,
        ticket_status=ticket.status,
        classification=classification or ticket_repository.latest_classification(db, ticket_id),
        suggestion=suggestion,
    )


@router.post(
    "/{ticket_id}/analyze",
    response_model=AISuggestionResponse | AnalyzeAccepted,
    responses={202: {"model": AnalyzeAccepted}},
)
def analyze_ticket(
    ticket_id: uuid.UUID,
    background_tasks: BackgroundTasks,
    response: Response,
    wait: bool = Query(default=False, description="Run synchronously and return the suggestion"),
    db: Session = Depends(get_db),
):
    """(Re)run classification, retrieval and resolution generation for a ticket.

    Default: returns 202 and processes in the background. `?wait=true` blocks and returns the result.
    """
    ticket = ticket_service.get_ticket_or_404(db, ticket_id)
    triage_service.ensure_analyzable(ticket)
    if wait:
        triage_service.run_triage(db, ticket_id)
        return _suggestion_response(db, ticket_id)
    background_tasks.add_task(triage_service.run_triage_background, ticket_id)
    response.status_code = status.HTTP_202_ACCEPTED
    return AnalyzeAccepted(
        ticket_id=ticket.id, ticket_status=ticket.status, message="Analysis started in the background"
    )


@router.get("/{ticket_id}/ai-suggestion", response_model=AISuggestionResponse)
def get_ai_suggestion(ticket_id: uuid.UUID, db: Session = Depends(get_db)):
    return _suggestion_response(db, ticket_id)
