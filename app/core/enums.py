"""Domain enumerations shared by the database, schemas and services."""
from enum import Enum


class TicketCategory(str, Enum):
    AUTHENTICATION = "Authentication"
    BANKING_SERVICES = "Banking Services"
    PAYMENTS = "Payments"
    ACCOUNT_MANAGEMENT = "Account Management"
    TECHNICAL_ISSUES = "Technical Issues"
    API_INTEGRATION = "API Integration"
    GENERAL_SUPPORT = "General Support"


class TicketPriority(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class TicketStatus(str, Enum):
    OPEN = "OPEN"
    AI_ANALYZED = "AI_ANALYZED"
    PENDING_REVIEW = "PENDING_REVIEW"
    APPROVED = "APPROVED"
    RESOLVED = "RESOLVED"
    REJECTED = "REJECTED"


class SuggestionStatus(str, Enum):
    PENDING_REVIEW = "PENDING_REVIEW"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"
    SUPERSEDED = "SUPERSEDED"


class ReviewDecision(str, Enum):
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"
    RESOLVED = "RESOLVED"


class AISource(str, Enum):
    """Where an AI artefact came from. FALLBACK means no LLM was involved."""

    LLM = "llm"
    FALLBACK = "fallback"


def values(enum_cls: type[Enum]) -> list[str]:
    return [member.value for member in enum_cls]
