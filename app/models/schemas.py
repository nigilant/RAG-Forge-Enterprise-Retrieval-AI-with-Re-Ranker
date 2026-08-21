"""Pydantic schemas for RAG Forge API request/response models."""

from datetime import datetime
from pydantic import BaseModel, Field


class DocumentMetadata(BaseModel):
    """Metadata for an ingested document."""

    source_file: str
    file_type: str
    page_number: int | None = None
    chunk_index: int
    upload_timestamp: str


class DocumentChunk(BaseModel):
    """A single document chunk with its metadata."""

    content: str
    metadata: DocumentMetadata


class IngestRequest(BaseModel):
    """Request to ingest a document (used internally)."""

    file_path: str
    file_name: str


class IngestResponse(BaseModel):
    """Response after document ingestion."""

    message: str
    file_name: str
    num_chunks: int
    file_type: str


class QueryRequest(BaseModel):
    """Request to query the RAG system."""

    question: str = Field(..., min_length=1, description="The question to ask")
    use_reranker: bool = Field(default=True, description="Whether to use the re-ranker")
    top_k_retrieval: int = Field(default=20, ge=1, le=100, description="Number of chunks to retrieve")
    top_k_rerank: int = Field(default=5, ge=1, le=50, description="Number of chunks after re-ranking")


class SourceInfo(BaseModel):
    """Source information for a retrieved chunk."""

    file_name: str
    page_number: int | None = None
    chunk_index: int
    relevance_score: float
    content_preview: str = Field(description="First 200 chars of the chunk")


class QueryResponse(BaseModel):
    """Response from the RAG pipeline."""

    answer: str
    sources: list[SourceInfo]
    retrieval_time_ms: float
    rerank_time_ms: float
    generation_time_ms: float
    total_time_ms: float
    reranker_used: bool


class CompareResponse(BaseModel):
    """Response comparing results with and without re-ranker."""

    with_reranker: QueryResponse
    without_reranker: QueryResponse


class DocumentInfo(BaseModel):
    """Information about an ingested document."""

    file_name: str
    file_type: str
    num_chunks: int
    ingested_at: str


class HealthResponse(BaseModel):
    """System health check response."""

    status: str = "healthy"
    total_documents: int
    total_chunks: int
    embedding_model: str
    reranker_model: str
    llm_model: str
