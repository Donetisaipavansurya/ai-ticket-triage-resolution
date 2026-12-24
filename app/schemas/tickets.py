import uuid
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.core.enums import TicketCategory, TicketPriority, TicketStatus
from app.schemas.ai import ClassificationOut, SuggestionOut


def _strip_required(value: Any) -> Any:
    return value.strip() if isinstance(value, str) else value


class TicketCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str = Field(min_length=3, max_length=200)
    description: str = Field(min_length=10, max_length=10000)
    category: TicketCategory | None = None
    priority: TicketPriority | None = None
    assigned_agent: str | None = Field(default=None, min_length=1, max_length=120)

    _strip = field_validator("title", "description", "assigned_agent", mode="before")(_strip_required)


class TicketUpdate(BaseModel):
    """Partial update. `status` only allows reopening; see README for the transition rules."""

    model_config = ConfigDict(extra="forbid")

    title: str | None = Field(default=None, min_length=3, max_length=200)
    description: str | None = Field(default=None, min_length=10, max_length=10000)
    category: TicketCategory | None = None
    priority: TicketPriority | None = None
    status: TicketStatus | None = None
    assigned_agent: str | None = Field(default=None, max_length=120)
    updated_by: str = Field(default="api", min_length=1, max_length=120)

    _strip = field_validator("title", "description", "assigned_agent", "updated_by", mode="before")(_strip_required)


class TicketOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    title: str
    description: str
    category: TicketCategory | None
    priority: TicketPriority
    status: TicketStatus
    assigned_agent: str | None
    ai_classification: dict[str, Any] | None
    final_resolution: str | None
    resolved_at: datetime | None
    created_at: datetime
    updated_at: datetime


class TicketDetail(TicketOut):
    latest_classification: ClassificationOut | None = None
    latest_suggestion: SuggestionOut | None = None


class TicketList(BaseModel):
    items: list[TicketOut]
    total: int
    limit: int
    offset: int


class TicketHistoryOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    ticket_id: uuid.UUID
    event_type: str
    actor: str
    from_status: str | None
    to_status: str | None
    details: dict[str, Any]
    created_at: datetime
