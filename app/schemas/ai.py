"""Schemas for AI output. The first two validate raw LLM responses."""
import uuid
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.core.enums import AISource, SuggestionStatus, TicketCategory, TicketPriority


def _normalise(value: Any) -> Any:
    return " ".join(str(value).replace("_", " ").replace("-", " ").split()).lower() if isinstance(value, str) else value


class ClassificationResult(BaseModel):
    """Structured classification. Anything the LLM returns must validate against this."""

    model_config = ConfigDict(extra="ignore")

    category: TicketCategory = Field(description="One of the allowed support categories")
    priority: TicketPriority = Field(description="LOW, MEDIUM, HIGH or CRITICAL")
    underlying_issue: str = Field(min_length=3, max_length=500, description="The root problem in one sentence")
    explanation: str = Field(min_length=3, max_length=1000, description="Why this category and priority were chosen")
    confidence: float = Field(ge=0.0, le=1.0, description="Confidence between 0 and 1")

    @field_validator("category", mode="before")
    @classmethod
    def _category(cls, value: Any) -> Any:
        wanted = _normalise(value)
        for member in TicketCategory:
            if wanted in (_normalise(member.value), _normalise(member.name)):
                return member
        return value

    @field_validator("priority", mode="before")
    @classmethod
    def _priority(cls, value: Any) -> Any:
        return value.strip().upper() if isinstance(value, str) else value

    @field_validator("underlying_issue", "explanation", mode="before")
    @classmethod
    def _strip(cls, value: Any) -> Any:
        return value.strip() if isinstance(value, str) else value


class ResolutionDraft(BaseModel):
    """Structured resolution returned by the LLM."""

    model_config = ConfigDict(extra="ignore")

    sufficient_context: bool = Field(
        description="true only if the provided documentation actually covers this problem"
    )
    resolution: str = Field(min_length=10, max_length=4000, description="Proposed reply to the customer")
    troubleshooting_steps: list[str] = Field(
        default_factory=list, max_length=12, description="Ordered troubleshooting steps taken from the documentation"
    )
    cited_sources: list[int] = Field(
        default_factory=list, description="Numbers of the context snippets the answer relies on"
    )

    @field_validator("troubleshooting_steps", mode="after")
    @classmethod
    def _clean_steps(cls, steps: list[str]) -> list[str]:
        return [s.strip() for s in steps if isinstance(s, str) and s.strip()]


class ClassificationOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    ticket_id: uuid.UUID
    category: TicketCategory
    priority: TicketPriority
    underlying_issue: str
    explanation: str
    confidence: float
    source: AISource
    model_name: str | None
    ai_metadata: dict[str, Any]
    created_at: datetime


class SourceReference(BaseModel):
    document_id: uuid.UUID
    document_name: str
    chunk_id: uuid.UUID
    chunk_index: int
    similarity: float
    excerpt: str
    cited: bool = False


class SuggestionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    ticket_id: uuid.UUID
    classification_id: uuid.UUID | None
    resolution_text: str
    troubleshooting_steps: list[str]
    sources: list[SourceReference]
    source: AISource
    is_fallback: bool
    grounded: bool
    model_name: str | None
    status: SuggestionStatus
    ai_metadata: dict[str, Any]
    created_at: datetime
    updated_at: datetime


class AISuggestionResponse(BaseModel):
    ticket_id: uuid.UUID
    ticket_status: str
    classification: ClassificationOut | None
    suggestion: SuggestionOut


class AnalyzeAccepted(BaseModel):
    ticket_id: uuid.UUID
    ticket_status: str
    message: str
