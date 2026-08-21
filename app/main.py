"""FastAPI application entry point for RAG Forge."""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.api.routes_health import router as health_router
from app.api.routes_ingest import router as ingest_router
from app.api.routes_query import router as query_router
from app.utils.logger import get_logger

logger = get_logger(__name__)


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    app = FastAPI(
        title="RAG Forge",
        description="Enterprise Retrieval AI with Re-Ranker - A production-grade RAG system with two-stage retrieval pipeline.",
        version="1.0.0",
        docs_url="/docs",
        redoc_url="/redoc",
    )

    # CORS middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Register routers
    app.include_router(health_router, prefix="/api", tags=["Health"])
    app.include_router(ingest_router, prefix="/api/ingest", tags=["Ingestion"])
    app.include_router(query_router, prefix="/api/query", tags=["Query"])

    @app.on_event("startup")
    async def startup_event():
        logger.info("RAG Forge API starting up...")
        logger.info("API docs available at /docs")

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn
    from app.config import get_settings
    settings = get_settings()
    uvicorn.run(
        "app.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=True,
    )
