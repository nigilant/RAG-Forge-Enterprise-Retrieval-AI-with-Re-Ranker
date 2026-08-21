"""Query and comparison endpoints for RAG Forge."""

from typing import Any

from fastapi import APIRouter, HTTPException

from app.core.rag_pipeline import get_pipeline
from app.models.schemas import CompareResponse, QueryRequest, QueryResponse, SourceInfo
from app.utils.logger import get_logger

logger = get_logger(__name__)
router = APIRouter()


def _build_query_response(result: dict[str, Any]) -> QueryResponse:
    """Construct a QueryResponse schema model from the pipeline query result dict.

    Args:
        result: Dictionary returned by RAGPipeline.query().

    Returns:
        QueryResponse: Validated Pydantic response object.
    """
    sources: list[SourceInfo] = []
    for s in result.get("sources", []):
        sources.append(
            SourceInfo(
                file_name=s.get("file_name", "unknown"),
                page_number=s.get("page_number"),
                chunk_index=int(s.get("chunk_index", 0)),
                relevance_score=float(s.get("relevance_score", 0.0)),
                content_preview=str(s.get("content_preview", ""))[:200],
            )
        )

    return QueryResponse(
        answer=result.get("answer", ""),
        sources=sources,
        retrieval_time_ms=float(result.get("retrieval_time_ms", 0.0)),
        rerank_time_ms=float(result.get("rerank_time_ms", 0.0)),
        generation_time_ms=float(result.get("generation_time_ms", 0.0)),
        total_time_ms=float(result.get("total_time_ms", 0.0)),
        reranker_used=bool(result.get("reranker_used", False)),
    )


@router.post("", response_model=QueryResponse)
@router.post("/", response_model=QueryResponse)
async def query_pipeline(request: QueryRequest) -> QueryResponse:
    """Execute standard RAG query with optional cross-encoder re-ranking.

    Performs dense vector retrieval from ChromaDB, applies cross-encoder re-ranking
    (if enabled), and synthesizes a grounded answer via Google Gemini.

    Args:
        request: Query request configuration including question, re-ranker toggle, and top-k limits.

    Returns:
        QueryResponse: Grounded answer, source citations, and stage-by-stage execution metrics.

    Raises:
        HTTPException: If query execution or answer generation fails.
    """
    try:
        logger.info(
            f"Processing query: '{request.question[:60]}...' "
            f"(reranker={request.use_reranker}, top_k_retrieval={request.top_k_retrieval}, top_k_rerank={request.top_k_rerank})"
        )
        pipeline = get_pipeline()
        result = pipeline.query(
            question=request.question,
            use_reranker=request.use_reranker,
            top_k_retrieval=request.top_k_retrieval,
            top_k_rerank=request.top_k_rerank,
        )
        return _build_query_response(result)
    except Exception as e:
        logger.error(f"Query processing failed: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Query processing failed: {str(e)}",
        )


@router.post("/compare", response_model=CompareResponse)
async def compare_pipeline(request: QueryRequest) -> CompareResponse:
    """Run side-by-side comparison of retrieval with and without cross-encoder re-ranking.

    Executes the query pipeline twice to evaluate relevance scores, source selection,
    timing performance, and generated answers.

    Args:
        request: Query request configuration.

    Returns:
        CompareResponse: Paired results with and without re-ranking.

    Raises:
        HTTPException: If comparison execution fails.
    """
    try:
        logger.info(f"Running comparison query: '{request.question[:60]}...'")
        pipeline = get_pipeline()

        # Run with re-ranker enabled
        result_with = pipeline.query(
            question=request.question,
            use_reranker=True,
            top_k_retrieval=request.top_k_retrieval,
            top_k_rerank=request.top_k_rerank,
        )

        # Run without re-ranker (baseline vector retrieval only)
        result_without = pipeline.query(
            question=request.question,
            use_reranker=False,
            top_k_retrieval=request.top_k_retrieval,
            top_k_rerank=request.top_k_rerank,
        )

        return CompareResponse(
            with_reranker=_build_query_response(result_with),
            without_reranker=_build_query_response(result_without),
        )
    except Exception as e:
        logger.error(f"Comparison query failed: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Comparison query failed: {str(e)}",
        )
