import uuid

from fastapi import APIRouter, BackgroundTasks, Depends, Query, status
from sqlalchemy.orm import Session

from app.core.enums import TicketCategory, TicketPriority, TicketStatus
from app.db.database import get_db
from app.schemas.ai import ClassificationOut, SuggestionOut
from app.repositories import ticket_repository
from app.schemas.tickets import TicketCreate, TicketDetail, TicketHistoryOut, TicketList, TicketOut, TicketUpdate
from app.services import ticket_service, triage_service

router = APIRouter(prefix="/api/v1/tickets", tags=["Tickets"])


@router.post("", response_model=TicketOut, status_code=status.HTTP_201_CREATED)
def create_ticket(payload: TicketCreate, background_tasks: BackgroundTasks, db: Session = Depends(get_db)):
    """Create a ticket. AI analysis starts in the background; the ticket is returned as OPEN."""
    ticket = ticket_service.create_ticket(db, payload)
    background_tasks.add_task(triage_service.run_triage_background, ticket.id)
    return ticket


@router.get("", response_model=TicketList)
def list_tickets(
    status_filter: TicketStatus | None = Query(default=None, alias="status"),
    category: TicketCategory | None = None,
    priority: TicketPriority | None = None,
    assigned_agent: str | None = Query(default=None, max_length=120),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
):
    items, total = ticket_repository.list_tickets(
        db,
        status=status_filter.value if status_filter else None,
        category=category.value if category else None,
        priority=priority.value if priority else None,
        assigned_agent=assigned_agent,
        limit=limit,
        offset=offset,
    )
    return TicketList(items=items, total=total, limit=limit, offset=offset)


@router.get("/{ticket_id}", response_model=TicketDetail)
def get_ticket(ticket_id: uuid.UUID, db: Session = Depends(get_db)):
    ticket = ticket_service.get_ticket_or_404(db, ticket_id)
    classification = ticket_repository.latest_classification(db, ticket_id)
    suggestion = ticket_repository.latest_suggestion(db, ticket_id)
    return TicketDetail(
        **TicketOut.model_validate(ticket).model_dump(),
        latest_classification=ClassificationOut.model_validate(classification) if classification else None,
        latest_suggestion=SuggestionOut.model_validate(suggestion) if suggestion else None,
    )


@router.patch("/{ticket_id}", response_model=TicketOut)
def update_ticket(ticket_id: uuid.UUID, payload: TicketUpdate, db: Session = Depends(get_db)):
    """Update fields, assign an agent (`assigned_agent`) or reopen (`status: OPEN`)."""
    return ticket_service.update_ticket(db, ticket_id, payload)


@router.get("/{ticket_id}/history", response_model=list[TicketHistoryOut])
def get_ticket_history(ticket_id: uuid.UUID, db: Session = Depends(get_db)):
    return ticket_service.get_history(db, ticket_id)
