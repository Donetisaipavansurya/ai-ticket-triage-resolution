import uuid
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.core.enums import ReviewDecision
from app.schemas.tickets import TicketOut


def _strip(value: Any) -> Any:
    return value.strip() if isinstance(value, str) else value


class ApproveRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reviewer: str = Field(min_length=1, max_length=120)
    comments: str | None = Field(default=None, max_length=4000)
    final_response: str | None = Field(
        default=None,
        min_length=10,
        max_length=8000,
        description="Optional edited resolution. Omit to approve the AI text unchanged.",
    )

    _clean = field_validator("reviewer", "comments", "final_response", mode="before")(_strip)


class RejectRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reviewer: str = Field(min_length=1, max_length=120)
    comments: str = Field(min_length=3, max_length=4000, description="Why the suggestion is rejected")

    _clean = field_validator("reviewer", "comments", mode="before")(_strip)


class ResolveRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reviewer: str = Field(min_length=1, max_length=120)
    comments: str | None = Field(default=None, max_length=4000)
    final_response: str | None = Field(
        default=None,
        min_length=10,
        max_length=8000,
        description="Optional last edit of the approved resolution.",
    )

    _clean = field_validator("reviewer", "comments", "final_response", mode="before")(_strip)


class ReviewActionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    ticket_id: uuid.UUID
    suggestion_id: uuid.UUID | None
    reviewer: str
    decision: ReviewDecision
    comments: str | None
    ai_response: str | None
    final_response: str | None
    response_modified: bool
    created_at: datetime


class ReviewResponse(BaseModel):
    ticket: TicketOut
    review: ReviewActionOut
