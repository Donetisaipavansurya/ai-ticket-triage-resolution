"""Persistence and vector search for the knowledge base."""
import math
import uuid

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.db.models import KnowledgeChunk, KnowledgeDocument


def get_document(session: Session, document_id: uuid.UUID) -> KnowledgeDocument | None:
    return session.get(KnowledgeDocument, document_id)


def get_document_by_hash(session: Session, content_hash: str) -> KnowledgeDocument | None:
    return session.scalar(select(KnowledgeDocument).where(KnowledgeDocument.content_hash == content_hash))


def list_documents(session: Session) -> list[KnowledgeDocument]:
    return list(session.scalars(select(KnowledgeDocument).order_by(KnowledgeDocument.created_at.desc())))


def count_documents(session: Session) -> int:
    return session.scalar(select(func.count()).select_from(KnowledgeDocument)) or 0


def count_chunks(session: Session) -> int:
    return session.scalar(select(func.count()).select_from(KnowledgeChunk)) or 0


def add_document(session: Session, document: KnowledgeDocument, chunks: list[KnowledgeChunk]) -> KnowledgeDocument:
    document.chunks = chunks
    session.add(document)
    session.flush()
    return document


def delete_document(session: Session, document: KnowledgeDocument) -> None:
    session.delete(document)
    session.flush()


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0


def search_similar(
    session: Session, query_embedding: list[float], limit: int
) -> list[tuple[KnowledgeChunk, str, float]]:
    """Return (chunk, document filename, cosine similarity), best first.

    PostgreSQL: pgvector cosine distance (`<=>`), served by the HNSW index.
    Other dialects (SQLite in tests): the same ranking computed in Python.
    """
    if session.get_bind().dialect.name == "postgresql":
        distance = KnowledgeChunk.embedding.cosine_distance(query_embedding)
        rows = session.execute(
            select(KnowledgeChunk, KnowledgeDocument.filename, distance.label("distance"))
            .join(KnowledgeDocument, KnowledgeDocument.id == KnowledgeChunk.document_id)
            .order_by(distance)
            .limit(limit)
        ).all()
        return [(chunk, filename, 1.0 - float(dist)) for chunk, filename, dist in rows]

    rows = session.execute(
        select(KnowledgeChunk, KnowledgeDocument.filename).join(
            KnowledgeDocument, KnowledgeDocument.id == KnowledgeChunk.document_id
        )
    ).all()
    scored = [(chunk, filename, _cosine(query_embedding, list(chunk.embedding))) for chunk, filename in rows]
    scored.sort(key=lambda item: item[2], reverse=True)
    return scored[:limit]
