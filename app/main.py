"""FastAPI application factory."""
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from sqlalchemy import text

from app.api.routes import ai, analytics, knowledge, review, tickets
from app.core.config import get_settings
from app.core.exceptions import register_exception_handlers
from app.core.logging import configure_logging
from app.db.database import session_scope
from app.middleware.request_id import RequestIDMiddleware
from app.services import embedding_service, rag_service

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    logger.info(
        "application starting",
        extra={
            "environment": settings.environment,
            "ai_mode": "llm" if settings.llm_enabled else "fallback",
            "llm_model": settings.llm_model if settings.llm_enabled else None,
            "embedding_model": embedding_service.embedding_model_label(),
        },
    )
    if settings.seed_knowledge_base:
        try:
            with session_scope() as session:
                count = rag_service.seed_knowledge_base(session)
            if count:
                logger.info("sample knowledge base ingested", extra={"documents": count})
        except Exception as exc:  # the API must still start; uploads can be retried later
            logger.error("knowledge base seeding failed", extra={"error_type": type(exc).__name__})
    try:
        # Load the embedding model now so the first ticket is not delayed by it.
        embedding_service.embed_query("warm up")
    except Exception as exc:
        logger.error("embedding model could not be loaded", extra={"error_type": type(exc).__name__})
    yield


def create_app() -> FastAPI:
    settings = get_settings()
    secret = settings.llm_api_key.get_secret_value() if settings.llm_api_key else ""
    configure_logging(settings.log_level, secrets=(secret,))

    app = FastAPI(
        title=settings.app_name,
        version="1.0.0",
        description="AI-assisted support ticket triage with RAG-grounded suggestions and human review.",
        lifespan=lifespan,
    )
    app.add_middleware(RequestIDMiddleware)
    register_exception_handlers(app)

    @app.get("/health", tags=["Health"])
    def health():
        try:
            with session_scope() as session:
                session.execute(text("SELECT 1"))
            database = "ok"
        except Exception as exc:
            logger.error("health check: database unreachable", extra={"error_type": type(exc).__name__})
            database = "unavailable"
        body = {
            "status": "ok" if database == "ok" else "degraded",
            "database": database,
            "ai_mode": "llm" if settings.llm_enabled else "fallback",
            "embedding_model": embedding_service.embedding_model_label(),
        }
        return JSONResponse(status_code=200 if database == "ok" else 503, content=body)

    app.include_router(tickets.router)
    app.include_router(ai.router)
    app.include_router(review.router)
    app.include_router(knowledge.router)
    app.include_router(analytics.router)
    return app


app = create_app()
