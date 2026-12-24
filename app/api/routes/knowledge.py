import uuid

from fastapi import APIRouter, Depends, File, Response, UploadFile, status
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.exceptions import PayloadTooLargeError
from app.db.database import get_db
from app.repositories import knowledge_repository
from app.schemas.knowledge import KnowledgeDocumentList, KnowledgeDocumentOut
from app.services import rag_service

router = APIRouter(prefix="/api/v1/knowledge", tags=["Knowledge"])


@router.post("/upload", response_model=KnowledgeDocumentOut, status_code=status.HTTP_201_CREATED)
def upload_document(file: UploadFile = File(...), db: Session = Depends(get_db)):
    """Ingest a PDF, TXT or Markdown file: extract text, chunk, embed and store in pgvector."""
    limit = get_settings().max_upload_bytes
    data = file.file.read(limit + 1)
    if len(data) > limit:
        raise PayloadTooLargeError(f"Document exceeds the {limit} byte limit")
    return rag_service.ingest_document(db, file.filename or "", data)


@router.get("/documents", response_model=KnowledgeDocumentList)
def list_documents(db: Session = Depends(get_db)):
    documents = knowledge_repository.list_documents(db)
    return KnowledgeDocumentList(items=documents, total=len(documents))


@router.delete("/documents/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_document(document_id: uuid.UUID, db: Session = Depends(get_db)):
    rag_service.delete_document(db, document_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
