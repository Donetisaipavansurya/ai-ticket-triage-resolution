"""SQLAlchemy 2.x ORM models.

PostgreSQL is the production database (JSONB + pgvector). The types carry SQLite
variants so the unit-test suite can run without a PostgreSQL server.
"""
import uuid
from datetime import datetime, timezone
from typing import Any

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    JSON,
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    Uuid,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

from app.core.config import get_settings
from app.core.enums import (
    AISource,
    ReviewDecision,
    SuggestionStatus,
    TicketCategory,
    TicketPriority,
    TicketStatus,
    values,
)

EMBEDDING_DIMENSION = get_settings().embedding_dimension

JsonType = JSON().with_variant(JSONB(), "postgresql")
EmbeddingType = Vector(EMBEDDING_DIMENSION).with_variant(JSON(), "sqlite")


def _in(column: str, enum_cls) -> str:
    quoted = ", ".join("'" + v.replace("'", "''") + "'" for v in values(enum_cls))
    return f"{column} IN ({quoted})"


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class TimestampMixin:
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow, server_default=func.now(), nullable=False
    )


class Ticket(TimestampMixin, Base):
    __tablename__ = "tickets"
    __table_args__ = (
        CheckConstraint(f"category IS NULL OR {_in('category', TicketCategory)}", name="ck_tickets_category"),
        CheckConstraint(_in("priority", TicketPriority), name="ck_tickets_priority"),
        CheckConstraint(_in("status", TicketStatus), name="ck_tickets_status"),
        Index("ix_tickets_status", "status"),
        Index("ix_tickets_category", "category"),
        Index("ix_tickets_priority", "priority"),
        Index("ix_tickets_assigned_agent", "assigned_agent"),
        Index("ix_tickets_created_at", "created_at"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    title: Mapped[str] = mapped_column(String(200), nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False)
    category: Mapped[str | None] = mapped_column(String(40), nullable=True)
    priority: Mapped[str] = mapped_column(String(16), nullable=False, default=TicketPriority.MEDIUM.value)
    status: Mapped[str] = mapped_column(String(24), nullable=False, default=TicketStatus.OPEN.value)
    assigned_agent: Mapped[str | None] = mapped_column(String(120), nullable=True)
    ai_classification: Mapped[dict[str, Any] | None] = mapped_column(JsonType, nullable=True)
    final_resolution: Mapped[str | None] = mapped_column(Text, nullable=True)
    resolved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    classifications: Mapped[list["TicketClassification"]] = relationship(
        back_populates="ticket", cascade="all, delete-orphan", passive_deletes=True
    )
    suggestions: Mapped[list["AISuggestion"]] = relationship(
        back_populates="ticket", cascade="all, delete-orphan", passive_deletes=True
    )
    review_actions: Mapped[list["ReviewAction"]] = relationship(
        back_populates="ticket", cascade="all, delete-orphan", passive_deletes=True
    )
    history: Mapped[list["TicketHistory"]] = relationship(
        back_populates="ticket", cascade="all, delete-orphan", passive_deletes=True
    )


class TicketClassification(Base):
    __tablename__ = "ticket_classifications"
    __table_args__ = (
        CheckConstraint(_in("category", TicketCategory), name="ck_classifications_category"),
        CheckConstraint(_in("priority", TicketPriority), name="ck_classifications_priority"),
        CheckConstraint(_in("source", AISource), name="ck_classifications_source"),
        CheckConstraint("confidence >= 0 AND confidence <= 1", name="ck_classifications_confidence"),
        Index("ix_ticket_classifications_ticket_id_created_at", "ticket_id", "created_at"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    ticket_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("tickets.id", ondelete="CASCADE"), nullable=False)
    category: Mapped[str] = mapped_column(String(40), nullable=False)
    priority: Mapped[str] = mapped_column(String(16), nullable=False)
    underlying_issue: Mapped[str] = mapped_column(Text, nullable=False)
    explanation: Mapped[str] = mapped_column(Text, nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    source: Mapped[str] = mapped_column(String(16), nullable=False)
    model_name: Mapped[str | None] = mapped_column(String(120), nullable=True)
    ai_metadata: Mapped[dict[str, Any]] = mapped_column(JsonType, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, server_default=func.now(), nullable=False
    )

    ticket: Mapped[Ticket] = relationship(back_populates="classifications")


class AISuggestion(TimestampMixin, Base):
    __tablename__ = "ai_suggestions"
    __table_args__ = (
        CheckConstraint(_in("status", SuggestionStatus), name="ck_ai_suggestions_status"),
        CheckConstraint(_in("source", AISource), name="ck_ai_suggestions_source"),
        Index("ix_ai_suggestions_ticket_id_created_at", "ticket_id", "created_at"),
        Index("ix_ai_suggestions_status", "status"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    ticket_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("tickets.id", ondelete="CASCADE"), nullable=False)
    classification_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("ticket_classifications.id", ondelete="SET NULL"), nullable=True
    )
    resolution_text: Mapped[str] = mapped_column(Text, nullable=False)
    troubleshooting_steps: Mapped[list[str]] = mapped_column(JsonType, nullable=False, default=list)
    sources: Mapped[list[dict[str, Any]]] = mapped_column(JsonType, nullable=False, default=list)
    source: Mapped[str] = mapped_column(String(16), nullable=False)
    is_fallback: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    # False when no supporting documentation was found: the text is then only a notice.
    grounded: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    model_name: Mapped[str | None] = mapped_column(String(120), nullable=True)
    status: Mapped[str] = mapped_column(String(24), nullable=False, default=SuggestionStatus.PENDING_REVIEW.value)
    ai_metadata: Mapped[dict[str, Any]] = mapped_column(JsonType, nullable=False, default=dict)

    ticket: Mapped[Ticket] = relationship(back_populates="suggestions")


class KnowledgeDocument(TimestampMixin, Base):
    __tablename__ = "knowledge_documents"
    __table_args__ = (
        UniqueConstraint("content_hash", name="uq_knowledge_documents_content_hash"),
        CheckConstraint("chunk_count >= 0", name="ck_knowledge_documents_chunk_count"),
        Index("ix_knowledge_documents_filename", "filename"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    content_type: Mapped[str] = mapped_column(String(100), nullable=False)
    file_size: Mapped[int] = mapped_column(Integer, nullable=False)
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    chunk_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    embedding_model: Mapped[str] = mapped_column(String(200), nullable=False)

    chunks: Mapped[list["KnowledgeChunk"]] = relationship(
        back_populates="document", cascade="all, delete-orphan", passive_deletes=True
    )


class KnowledgeChunk(Base):
    __tablename__ = "knowledge_chunks"
    __table_args__ = (
        UniqueConstraint("document_id", "chunk_index", name="uq_knowledge_chunks_document_chunk"),
        Index(
            "ix_knowledge_chunks_embedding_hnsw",
            "embedding",
            postgresql_using="hnsw",
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    document_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("knowledge_documents.id", ondelete="CASCADE"), nullable=False
    )
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    embedding: Mapped[list[float]] = mapped_column(EmbeddingType, nullable=False)
    chunk_metadata: Mapped[dict[str, Any]] = mapped_column(JsonType, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, server_default=func.now(), nullable=False
    )

    document: Mapped[KnowledgeDocument] = relationship(back_populates="chunks")


class ReviewAction(Base):
    """Immutable audit trail of human review decisions."""

    __tablename__ = "review_actions"
    __table_args__ = (
        CheckConstraint(_in("decision", ReviewDecision), name="ck_review_actions_decision"),
        Index("ix_review_actions_ticket_id_created_at", "ticket_id", "created_at"),
        Index("ix_review_actions_reviewer", "reviewer"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    ticket_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("tickets.id", ondelete="CASCADE"), nullable=False)
    suggestion_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("ai_suggestions.id", ondelete="SET NULL"), nullable=True
    )
    reviewer: Mapped[str] = mapped_column(String(120), nullable=False)
    decision: Mapped[str] = mapped_column(String(16), nullable=False)
    comments: Mapped[str | None] = mapped_column(Text, nullable=True)
    ai_response: Mapped[str | None] = mapped_column(Text, nullable=True)
    final_response: Mapped[str | None] = mapped_column(Text, nullable=True)
    response_modified: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, server_default=func.now(), nullable=False
    )

    ticket: Mapped[Ticket] = relationship(back_populates="review_actions")


class TicketHistory(Base):
    __tablename__ = "ticket_history"
    __table_args__ = (Index("ix_ticket_history_ticket_id_created_at", "ticket_id", "created_at"),)

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    ticket_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("tickets.id", ondelete="CASCADE"), nullable=False)
    event_type: Mapped[str] = mapped_column(String(48), nullable=False)
    actor: Mapped[str] = mapped_column(String(120), nullable=False)
    from_status: Mapped[str | None] = mapped_column(String(24), nullable=True)
    to_status: Mapped[str | None] = mapped_column(String(24), nullable=True)
    details: Mapped[dict[str, Any]] = mapped_column(JsonType, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, server_default=func.now(), nullable=False
    )

    ticket: Mapped[Ticket] = relationship(back_populates="history")
