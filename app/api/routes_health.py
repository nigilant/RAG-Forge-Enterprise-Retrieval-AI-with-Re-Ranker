"""Health check endpoint for RAG Forge."""

from fastapi import APIRouter
from app.models.schemas import HealthResponse
from app.config import get_settings
from app.utils.logger import get_logger

logger = get_logger(__name__)
router = APIRouter()


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """Check system health and return status with configuration info."""
    try:
        from app.core.rag_pipeline import get_pipeline
        pipeline = get_pipeline()
        stats = pipeline.get_stats()
        settings = get_settings()

        return HealthResponse(
            status="healthy",
            total_documents=stats.get("total_documents", 0),
            total_chunks=stats.get("total_chunks", 0),
            embedding_model=settings.embedding_model,
            reranker_model=settings.re_ranker_model,
            llm_model=settings.llm_model,
        )
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        return HealthResponse(
            status=f"unhealthy: {str(e)}",
            total_documents=0,
            total_chunks=0,
            embedding_model="unknown",
            reranker_model="unknown",
            llm_model="unknown",
        )
