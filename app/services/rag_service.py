"""RAG pipeline: ingestion (parse -> split -> embed -> store) and retrieval."""
import hashlib
import logging
import uuid
from pathlib import Path, PurePath
from typing import Any

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_text_splitters import MarkdownTextSplitter, RecursiveCharacterTextSplitter
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.exceptions import (
    ConflictError,
    DocumentProcessingError,
    EmbeddingError,
    NotFoundError,
    PayloadTooLargeError,
    RetrievalError,
)
from app.db.models import KnowledgeChunk, KnowledgeDocument
from app.repositories import knowledge_repository
from app.schemas.knowledge import RetrievedChunk
from app.services import embedding_service
from app.utils.document_parser import SUPPORTED_EXTENSIONS, detect_extension, extract_text

logger = logging.getLogger(__name__)


def split_text(text: str, extension: str) -> list[str]:
    settings = get_settings()
    splitter_cls = MarkdownTextSplitter if extension == ".md" else RecursiveCharacterTextSplitter
    splitter = splitter_cls(chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap)
    return [chunk.strip() for chunk in splitter.split_text(text) if chunk.strip()]


def ingest_document(session: Session, filename: str, data: bytes) -> KnowledgeDocument:
    """Parse, chunk, embed and persist one document. Commits on success."""
    settings = get_settings()
    safe_name = PurePath(filename or "").name
    extension = detect_extension(safe_name)
    if len(data) > settings.max_upload_bytes:
        raise PayloadTooLargeError(f"Document exceeds the {settings.max_upload_bytes} byte limit")

    text = extract_text(safe_name, data)
    content_hash = hashlib.sha256(data).hexdigest()
    existing = knowledge_repository.get_document_by_hash(session, content_hash)
    if existing is not None:
        raise ConflictError(
            f"This document was already ingested as '{existing.filename}'",
            details={"document_id": str(existing.id)},
        )

    chunks = split_text(text, extension)
    if not chunks:
        raise DocumentProcessingError("The document produced no text chunks")
    embeddings = embedding_service.embed_texts(chunks)

    document = KnowledgeDocument(
        filename=safe_name,
        content_type=SUPPORTED_EXTENSIONS[extension],
        file_size=len(data),
        content_hash=content_hash,
        chunk_count=len(chunks),
        embedding_model=embedding_service.embedding_model_label(),
    )
    chunk_rows = [
        KnowledgeChunk(
            chunk_index=index,
            content=content,
            embedding=embedding,
            chunk_metadata={"source": safe_name, "chunk_index": index, "characters": len(content)},
        )
        for index, (content, embedding) in enumerate(zip(chunks, embeddings))
    ]
    knowledge_repository.add_document(session, document, chunk_rows)
    session.commit()
    logger.info("document ingested", extra={"document": safe_name, "chunks": len(chunks)})
    return document


def delete_document(session: Session, document_id: uuid.UUID) -> None:
    document = knowledge_repository.get_document(session, document_id)
    if document is None:
        raise NotFoundError(f"Knowledge document {document_id} not found")
    knowledge_repository.delete_document(session, document)
    session.commit()


class KnowledgeRetriever(BaseRetriever):
    """LangChain retriever backed by the knowledge_chunks table (pgvector)."""

    session: Any
    k: int = 5
    min_similarity: float = 0.0

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun | None = None
    ) -> list[Document]:
        query_embedding = embedding_service.embed_query(query)
        try:
            rows = knowledge_repository.search_similar(self.session, query_embedding, self.k)
        except SQLAlchemyError as exc:
            self.session.rollback()
            logger.error("vector search failed", extra={"error_type": type(exc).__name__})
            raise RetrievalError("Vector similarity search failed") from exc
        return [
            Document(
                page_content=chunk.content,
                metadata={
                    "chunk_id": str(chunk.id),
                    "document_id": str(chunk.document_id),
                    "source": filename,
                    "chunk_index": chunk.chunk_index,
                    "similarity": round(similarity, 4),
                },
            )
            for chunk, filename, similarity in rows
            if similarity >= self.min_similarity
        ]


def retrieve(session: Session, query: str, k: int | None = None) -> list[RetrievedChunk]:
    """Top-k semantically similar chunks for a query, weakest matches filtered out."""
    settings = get_settings()
    retriever = KnowledgeRetriever(
        session=session, k=k or settings.retrieval_top_k, min_similarity=settings.retrieval_min_similarity
    )
    try:
        documents = retriever.invoke(query)
    except (RetrievalError, EmbeddingError):
        raise
    except Exception as exc:
        logger.error("retrieval failed", extra={"error_type": type(exc).__name__})
        raise RetrievalError("Knowledge retrieval failed") from exc
    return [
        RetrievedChunk(
            chunk_id=doc.metadata["chunk_id"],
            document_id=doc.metadata["document_id"],
            document_name=doc.metadata["source"],
            chunk_index=doc.metadata["chunk_index"],
            content=doc.page_content,
            similarity=doc.metadata["similarity"],
        )
        for doc in documents
    ]


def build_context(chunks: list[RetrievedChunk]) -> str:
    """Numbered context block handed to the LLM; the numbers are what it cites."""
    return "\n\n".join(
        f"[{number}] Source: {chunk.document_name} (section {chunk.chunk_index + 1})\n{chunk.content}"
        for number, chunk in enumerate(chunks, start=1)
    )


def seed_knowledge_base(session: Session, directory: Path | None = None) -> int:
    """Ingest the bundled sample documents when the knowledge base is empty."""
    directory = directory or get_settings().knowledge_base_dir
    if knowledge_repository.count_documents(session) > 0 or not directory.is_dir():
        return 0
    ingested = 0
    for path in sorted(directory.iterdir()):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        try:
            ingest_document(session, path.name, path.read_bytes())
            ingested += 1
        except ConflictError:
            session.rollback()
    return ingested
