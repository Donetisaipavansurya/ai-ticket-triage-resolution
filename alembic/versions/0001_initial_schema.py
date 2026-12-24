"""Initial schema: tickets, AI artefacts, knowledge base (pgvector), reviews, history.

Revision ID: 0001_initial_schema
Revises:
Create Date: 2026-01-01 00:00:00
"""
import sqlalchemy as sa
from alembic import op
from pgvector.sqlalchemy import Vector
from sqlalchemy.dialects import postgresql

revision = "0001_initial_schema"
down_revision = None
branch_labels = None
depends_on = None

# Must match EMBEDDING_DIMENSION. Changing the embedding model to another size needs a new migration.
EMBEDDING_DIMENSION = 384

CATEGORIES = (
    "'Authentication', 'Banking Services', 'Payments', 'Account Management', "
    "'Technical Issues', 'API Integration', 'General Support'"
)
PRIORITIES = "'LOW', 'MEDIUM', 'HIGH', 'CRITICAL'"
STATUSES = "'OPEN', 'AI_ANALYZED', 'PENDING_REVIEW', 'APPROVED', 'RESOLVED', 'REJECTED'"
SUGGESTION_STATUSES = "'PENDING_REVIEW', 'APPROVED', 'REJECTED', 'SUPERSEDED'"
DECISIONS = "'APPROVED', 'REJECTED', 'RESOLVED'"
AI_SOURCES = "'llm', 'fallback'"


def _created_at() -> sa.Column:
    return sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False)


def _updated_at() -> sa.Column:
    return sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False)


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")

    op.create_table(
        "tickets",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("title", sa.String(200), nullable=False),
        sa.Column("description", sa.Text(), nullable=False),
        sa.Column("category", sa.String(40), nullable=True),
        sa.Column("priority", sa.String(16), nullable=False),
        sa.Column("status", sa.String(24), nullable=False),
        sa.Column("assigned_agent", sa.String(120), nullable=True),
        sa.Column("ai_classification", postgresql.JSONB(), nullable=True),
        sa.Column("final_resolution", sa.Text(), nullable=True),
        sa.Column("resolved_at", sa.DateTime(timezone=True), nullable=True),
        _created_at(),
        _updated_at(),
        sa.CheckConstraint(f"category IS NULL OR category IN ({CATEGORIES})", name="ck_tickets_category"),
        sa.CheckConstraint(f"priority IN ({PRIORITIES})", name="ck_tickets_priority"),
        sa.CheckConstraint(f"status IN ({STATUSES})", name="ck_tickets_status"),
    )
    op.create_index("ix_tickets_status", "tickets", ["status"])
    op.create_index("ix_tickets_category", "tickets", ["category"])
    op.create_index("ix_tickets_priority", "tickets", ["priority"])
    op.create_index("ix_tickets_assigned_agent", "tickets", ["assigned_agent"])
    op.create_index("ix_tickets_created_at", "tickets", ["created_at"])

    op.create_table(
        "ticket_classifications",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("ticket_id", sa.Uuid(), sa.ForeignKey("tickets.id", ondelete="CASCADE"), nullable=False),
        sa.Column("category", sa.String(40), nullable=False),
        sa.Column("priority", sa.String(16), nullable=False),
        sa.Column("underlying_issue", sa.Text(), nullable=False),
        sa.Column("explanation", sa.Text(), nullable=False),
        sa.Column("confidence", sa.Float(), nullable=False),
        sa.Column("source", sa.String(16), nullable=False),
        sa.Column("model_name", sa.String(120), nullable=True),
        sa.Column("ai_metadata", postgresql.JSONB(), nullable=False),
        _created_at(),
        sa.CheckConstraint(f"category IN ({CATEGORIES})", name="ck_classifications_category"),
        sa.CheckConstraint(f"priority IN ({PRIORITIES})", name="ck_classifications_priority"),
        sa.CheckConstraint(f"source IN ({AI_SOURCES})", name="ck_classifications_source"),
        sa.CheckConstraint("confidence >= 0 AND confidence <= 1", name="ck_classifications_confidence"),
    )
    op.create_index(
        "ix_ticket_classifications_ticket_id_created_at", "ticket_classifications", ["ticket_id", "created_at"]
    )

    op.create_table(
        "ai_suggestions",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("ticket_id", sa.Uuid(), sa.ForeignKey("tickets.id", ondelete="CASCADE"), nullable=False),
        sa.Column(
            "classification_id",
            sa.Uuid(),
            sa.ForeignKey("ticket_classifications.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column("resolution_text", sa.Text(), nullable=False),
        sa.Column("troubleshooting_steps", postgresql.JSONB(), nullable=False),
        sa.Column("sources", postgresql.JSONB(), nullable=False),
        sa.Column("source", sa.String(16), nullable=False),
        sa.Column("is_fallback", sa.Boolean(), nullable=False),
        sa.Column("grounded", sa.Boolean(), nullable=False),
        sa.Column("model_name", sa.String(120), nullable=True),
        sa.Column("status", sa.String(24), nullable=False),
        sa.Column("ai_metadata", postgresql.JSONB(), nullable=False),
        _created_at(),
        _updated_at(),
        sa.CheckConstraint(f"status IN ({SUGGESTION_STATUSES})", name="ck_ai_suggestions_status"),
        sa.CheckConstraint(f"source IN ({AI_SOURCES})", name="ck_ai_suggestions_source"),
    )
    op.create_index("ix_ai_suggestions_ticket_id_created_at", "ai_suggestions", ["ticket_id", "created_at"])
    op.create_index("ix_ai_suggestions_status", "ai_suggestions", ["status"])

    op.create_table(
        "knowledge_documents",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("filename", sa.String(255), nullable=False),
        sa.Column("content_type", sa.String(100), nullable=False),
        sa.Column("file_size", sa.Integer(), nullable=False),
        sa.Column("content_hash", sa.String(64), nullable=False),
        sa.Column("chunk_count", sa.Integer(), nullable=False),
        sa.Column("embedding_model", sa.String(200), nullable=False),
        _created_at(),
        _updated_at(),
        sa.UniqueConstraint("content_hash", name="uq_knowledge_documents_content_hash"),
        sa.CheckConstraint("chunk_count >= 0", name="ck_knowledge_documents_chunk_count"),
    )
    op.create_index("ix_knowledge_documents_filename", "knowledge_documents", ["filename"])

    op.create_table(
        "knowledge_chunks",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column(
            "document_id", sa.Uuid(), sa.ForeignKey("knowledge_documents.id", ondelete="CASCADE"), nullable=False
        ),
        sa.Column("chunk_index", sa.Integer(), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("embedding", Vector(EMBEDDING_DIMENSION), nullable=False),
        sa.Column("chunk_metadata", postgresql.JSONB(), nullable=False),
        _created_at(),
        sa.UniqueConstraint("document_id", "chunk_index", name="uq_knowledge_chunks_document_chunk"),
    )
    op.create_index(
        "ix_knowledge_chunks_embedding_hnsw",
        "knowledge_chunks",
        ["embedding"],
        postgresql_using="hnsw",
        postgresql_ops={"embedding": "vector_cosine_ops"},
    )

    op.create_table(
        "review_actions",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("ticket_id", sa.Uuid(), sa.ForeignKey("tickets.id", ondelete="CASCADE"), nullable=False),
        sa.Column(
            "suggestion_id", sa.Uuid(), sa.ForeignKey("ai_suggestions.id", ondelete="SET NULL"), nullable=True
        ),
        sa.Column("reviewer", sa.String(120), nullable=False),
        sa.Column("decision", sa.String(16), nullable=False),
        sa.Column("comments", sa.Text(), nullable=True),
        sa.Column("ai_response", sa.Text(), nullable=True),
        sa.Column("final_response", sa.Text(), nullable=True),
        sa.Column("response_modified", sa.Boolean(), nullable=False),
        _created_at(),
        sa.CheckConstraint(f"decision IN ({DECISIONS})", name="ck_review_actions_decision"),
    )
    op.create_index("ix_review_actions_ticket_id_created_at", "review_actions", ["ticket_id", "created_at"])
    op.create_index("ix_review_actions_reviewer", "review_actions", ["reviewer"])

    op.create_table(
        "ticket_history",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("ticket_id", sa.Uuid(), sa.ForeignKey("tickets.id", ondelete="CASCADE"), nullable=False),
        sa.Column("event_type", sa.String(48), nullable=False),
        sa.Column("actor", sa.String(120), nullable=False),
        sa.Column("from_status", sa.String(24), nullable=True),
        sa.Column("to_status", sa.String(24), nullable=True),
        sa.Column("details", postgresql.JSONB(), nullable=False),
        _created_at(),
    )
    op.create_index("ix_ticket_history_ticket_id_created_at", "ticket_history", ["ticket_id", "created_at"])


def downgrade() -> None:
    op.drop_table("ticket_history")
    op.drop_table("review_actions")
    op.drop_table("knowledge_chunks")
    op.drop_table("knowledge_documents")
    op.drop_table("ai_suggestions")
    op.drop_table("ticket_classifications")
    op.drop_table("tickets")
    # The vector extension is left installed: other schemas in the database may use it.
