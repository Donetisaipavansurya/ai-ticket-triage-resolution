import uuid

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.db.database import get_db
from app.schemas.review import ApproveRequest, RejectRequest, ResolveRequest, ReviewResponse
from app.services import review_service

router = APIRouter(prefix="/api/v1/tickets", tags=["Human Review"])


@router.post("/{ticket_id}/approve", response_model=ReviewResponse)
def approve_ticket(ticket_id: uuid.UUID, payload: ApproveRequest, db: Session = Depends(get_db)):
    """Approve the pending AI suggestion, optionally with an edited `final_response`."""
    ticket, review = review_service.approve(db, ticket_id, payload)
    return ReviewResponse(ticket=ticket, review=review)


@router.post("/{ticket_id}/reject", response_model=ReviewResponse)
def reject_ticket(ticket_id: uuid.UUID, payload: RejectRequest, db: Session = Depends(get_db)):
    """Reject the pending AI suggestion. Re-run /analyze to rework it."""
    ticket, review = review_service.reject(db, ticket_id, payload)
    return ReviewResponse(ticket=ticket, review=review)


@router.post("/{ticket_id}/resolve", response_model=ReviewResponse)
def resolve_ticket(ticket_id: uuid.UUID, payload: ResolveRequest, db: Session = Depends(get_db)):
    """Submit the final resolution. Only tickets in APPROVED can be resolved."""
    ticket, review = review_service.resolve(db, ticket_id, payload)
    return ReviewResponse(ticket=ticket, review=review)
