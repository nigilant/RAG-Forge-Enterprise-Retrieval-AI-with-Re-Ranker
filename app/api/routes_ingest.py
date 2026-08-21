"""Document ingestion endpoints for RAG Forge."""

import os
import shutil
from typing import Any

from fastapi import APIRouter, File, HTTPException, UploadFile

from app.core.rag_pipeline import get_pipeline
from app.models.schemas import DocumentInfo, IngestResponse
from app.utils.logger import get_logger

logger = get_logger(__name__)
router = APIRouter()

UPLOAD_DIR = os.path.join("data", "uploads")


@router.post("/upload", response_model=IngestResponse)
async def upload_document(file: UploadFile = File(...)) -> IngestResponse:
    """Upload and ingest a document into the RAG system.

    Supports PDF, DOCX, TXT, MD, HTML, and CSV files.
    Extracts text, generates chunks, computes embeddings, and indexes in ChromaDB.

    Args:
        file: The uploaded file.

    Returns:
        IngestResponse: Details about the ingested document and chunk count.

    Raises:
        HTTPException: If file upload or ingestion fails.
    """
    if not file.filename:
        raise HTTPException(status_code=400, detail="No filename provided in upload request.")

    try:
        os.makedirs(UPLOAD_DIR, exist_ok=True)
        file_path = os.path.join(UPLOAD_DIR, file.filename)

        logger.info(f"Saving uploaded file to {file_path}")
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        pipeline = get_pipeline()
        result = pipeline.ingest_document(file_path)

        return IngestResponse(
            message=result.get("message", "Document successfully ingested"),
            file_name=result.get("file_name", file.filename),
            num_chunks=result.get("num_chunks", 0),
            file_type=result.get("file_type", os.path.splitext(file.filename)[1].lower()),
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to ingest file '{file.filename}': {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Failed to ingest document '{file.filename}': {str(e)}",
        )


@router.get("/documents", response_model=list[DocumentInfo])
async def list_documents() -> list[DocumentInfo]:
    """List all ingested documents and their chunk statistics.

    Returns:
        list[DocumentInfo]: List of unique documents with metadata and chunk counts.

    Raises:
        HTTPException: If document retrieval fails.
    """
    try:
        pipeline = get_pipeline()
        docs = pipeline.list_documents()
        return [DocumentInfo(**doc) for doc in docs]
    except Exception as e:
        logger.error(f"Failed to list documents: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Failed to list documents: {str(e)}",
        )


@router.delete("/documents/{file_name}", response_model=dict[str, Any])
async def delete_document(file_name: str) -> dict[str, Any]:
    """Delete a document and all its chunks from the vector store.

    Args:
        file_name: Name or path of the document to delete.

    Returns:
        dict[str, Any]: Confirmation message and count of deleted chunks.

    Raises:
        HTTPException: If document deletion fails.
    """
    try:
        pipeline = get_pipeline()
        deleted_chunks = pipeline.delete_document(file_name)
        return {
            "message": f"Successfully deleted '{file_name}' ({deleted_chunks} chunks removed)",
            "file_name": file_name,
            "deleted_chunks": deleted_chunks,
        }
    except Exception as e:
        logger.error(f"Failed to delete document '{file_name}': {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Failed to delete document '{file_name}': {str(e)}",
        )


@router.delete("/clear", response_model=dict[str, str])
async def clear_all_documents() -> dict[str, str]:
    """Clear all indexed documents and embeddings from the vector store.

    Returns:
        dict[str, str]: Confirmation message.

    Raises:
        HTTPException: If clear operation fails.
    """
    try:
        pipeline = get_pipeline()
        pipeline.clear_all()
        return {
            "message": "All documents and embeddings have been successfully cleared from the vector store."
        }
    except Exception as e:
        logger.error(f"Failed to clear vector store: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Failed to clear vector store: {str(e)}",
        )
