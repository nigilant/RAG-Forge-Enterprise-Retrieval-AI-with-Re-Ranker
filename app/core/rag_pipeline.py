"""RAG Pipeline orchestration module for RAG Forge.

Combines document ingestion, embedding generation, ChromaDB vector search,
cross-encoder re-ranking, and Google Gemini response generation into
a unified, high-performance retrieval-augmented generation pipeline.
"""

from datetime import datetime
from pathlib import Path
import time
from typing import Any

from app.config import Settings, get_settings
from app.core.embeddings import get_embedding_function
from app.core.generator import ResponseGenerator, get_generator
from app.core.reranker import ReRanker, get_reranker
from app.core.vector_store import VectorStore
from app.utils.logger import get_logger

logger = get_logger(__name__)


class RAGPipeline:
    """Orchestrates end-to-end RAG workflow: ingest, retrieve, re-rank, and generate."""

    def __init__(self, settings: Settings | None = None) -> None:
        """Initialize all RAG Forge components using provided or default settings.

        Args:
            settings: Optional custom application settings. Defaults to cached settings.
        """
        self.settings = settings or get_settings()
        logger.info("Initializing RAG Forge pipeline components...")

        # Initialize Embedding function
        self.embedding_function = get_embedding_function(
            model_name=self.settings.EMBEDDING_MODEL
        )

        # Initialize Vector Store (ChromaDB)
        self.vector_store = VectorStore(
            persist_dir=self.settings.CHROMA_PERSIST_DIR,
            embedding_function=self.embedding_function,
        )

        # Initialize Cross-Encoder Re-Ranker
        self.reranker: ReRanker = get_reranker(
            model_name=self.settings.RE_RANKER_MODEL
        )

        # Initialize LLM Response Generator
        self.generator: ResponseGenerator = get_generator(
            google_api_key=self.settings.GOOGLE_API_KEY,
            model_name=self.settings.LLM_MODEL,
            temperature=self.settings.LLM_TEMPERATURE,
        )

        # Initialize Document Ingestor
        try:
            from app.core.ingestion import DocumentIngestor  # type: ignore

            self.ingestor: Any = DocumentIngestor(
                chunk_size=self.settings.CHUNK_SIZE,
                chunk_overlap=self.settings.CHUNK_OVERLAP,
            )
        except (ImportError, AttributeError):
            try:
                from app.core.ingestor import DocumentIngestor  # type: ignore

                self.ingestor = DocumentIngestor(
                    chunk_size=self.settings.CHUNK_SIZE,
                    chunk_overlap=self.settings.CHUNK_OVERLAP,
                )
            except (ImportError, AttributeError):
                logger.info("DocumentIngestor will be initialized upon first ingestion.")
                self.ingestor = None

        logger.info("RAG Forge pipeline initialized successfully.")

    def _get_ingestor(self) -> Any:
        """Get or initialize DocumentIngestor instance."""
        if self.ingestor is None:
            try:
                from app.core.ingestion import DocumentIngestor  # type: ignore
            except ImportError:
                from app.core.ingestor import DocumentIngestor  # type: ignore

            self.ingestor = DocumentIngestor(
                chunk_size=self.settings.CHUNK_SIZE,
                chunk_overlap=self.settings.CHUNK_OVERLAP,
            )
        return self.ingestor

    def ingest_document(self, file_path: str) -> dict[str, Any]:
        """Ingest and chunk a document, storing embeddings in ChromaDB.

        Args:
            file_path: Path to the target document.

        Returns:
            dict[str, Any]: Ingestion results including chunk count and file details.
        """
        try:
            path = Path(file_path)
            if not path.exists():
                raise FileNotFoundError(f"File not found: {file_path}")

            logger.info(f"Starting ingestion for file: {path.name}")
            ingestor = self._get_ingestor()

            # Support various method names on DocumentIngestor
            if hasattr(ingestor, "process_file"):
                documents = ingestor.process_file(str(path))
            elif hasattr(ingestor, "ingest_file"):
                documents = ingestor.ingest_file(str(path))
            elif hasattr(ingestor, "ingest"):
                documents = ingestor.ingest(str(path))
            elif hasattr(ingestor, "load_and_split"):
                documents = ingestor.load_and_split(str(path))
            else:
                raise AttributeError("DocumentIngestor has no recognized processing method.")

            if not documents:
                logger.warning(f"No chunks extracted from file: {path.name}")
                return {
                    "message": f"No content extracted from {path.name}",
                    "file_name": path.name,
                    "num_chunks": 0,
                    "file_type": path.suffix.lower(),
                }

            chunks_added = self.vector_store.add_documents(documents)
            logger.info(f"Successfully ingested '{path.name}' ({chunks_added} chunks).")

            return {
                "message": f"Successfully ingested {chunks_added} chunks from {path.name}",
                "file_name": path.name,
                "num_chunks": chunks_added,
                "file_type": path.suffix.lower(),
            }
        except Exception as e:
            logger.error(f"Failed to ingest document '{file_path}': {e}", exc_info=True)
            raise

    def query(
        self,
        question: str,
        use_reranker: bool = True,
        top_k_retrieval: int = 20,
        top_k_rerank: int = 5,
    ) -> dict[str, Any]:
        """Execute full RAG query pipeline with multi-stage timing.

        Stages:
        1. Retrieval: Dense vector similarity search via ChromaDB
        2. Re-Ranking: Cross-encoder scoring and re-ordering
        3. Generation: Grounded response synthesis via Google Gemini

        Args:
            question: The user query or question.
            use_reranker: Flag to toggle cross-encoder re-ranking.
            top_k_retrieval: Number of candidates retrieved in stage 1.
            top_k_rerank: Number of top documents to keep after re-ranking.

        Returns:
            dict[str, Any]: Query result dictionary matching QueryResponse schema.
        """
        logger.info(
            f"Query received: '{question[:60]}...' (reranker={use_reranker}, "
            f"top_k_retrieval={top_k_retrieval}, top_k_rerank={top_k_rerank})"
        )
        total_start = time.perf_counter()

        # Stage 1: Vector Similarity Retrieval
        retrieval_start = time.perf_counter()
        raw_results = self.vector_store.similarity_search(
            query=question,
            top_k=top_k_retrieval,
        )
        retrieval_time_ms = (time.perf_counter() - retrieval_start) * 1000

        # Stage 2: Cross-Encoder Re-Ranking
        rerank_start = time.perf_counter()
        if use_reranker and raw_results:
            reranked_results = self.reranker.rerank(
                query=question,
                documents=raw_results,
                top_k=top_k_rerank,
            )
        else:
            # Baseline: Take top-k from vector retrieval directly
            reranked_results = []
            for doc in raw_results[:top_k_rerank]:
                doc_copy = doc.copy()
                if "relevance_score" not in doc_copy:
                    # Normalized score approximation from distance
                    distance = doc_copy.get("distance", 0.0)
                    doc_copy["relevance_score"] = float(1.0 / (1.0 + max(0.0, distance)))
                reranked_results.append(doc_copy)
        rerank_time_ms = (time.perf_counter() - rerank_start) * 1000

        # Stage 3: LLM Response Generation
        generation_start = time.perf_counter()
        answer = self.generator.generate(
            query=question,
            context_chunks=reranked_results,
        )
        generation_time_ms = (time.perf_counter() - generation_start) * 1000

        total_time_ms = (time.perf_counter() - total_start) * 1000

        # Format sources to align with SourceInfo schema
        formatted_sources: list[dict[str, Any]] = []
        for doc in reranked_results:
            content = str(doc.get("content", ""))
            meta = doc.get("metadata", {}) or {}

            file_name = (
                meta.get("file_name")
                or meta.get("source_file")
                or Path(str(meta.get("source", "unknown"))).name
            )

            page_number = meta.get("page_number")
            if page_number is None:
                raw_page = meta.get("page")
                if raw_page is not None and str(raw_page).isdigit():
                    page_number = int(raw_page)
                else:
                    page_number = None

            chunk_index = meta.get("chunk_index", 0)
            try:
                chunk_index = int(chunk_index)
            except (ValueError, TypeError):
                chunk_index = 0

            score = float(doc.get("relevance_score", 0.0))

            formatted_sources.append(
                {
                    "file_name": file_name,
                    "page_number": page_number,
                    "chunk_index": chunk_index,
                    "relevance_score": round(score, 4),
                    "content_preview": content[:200],
                }
            )

        logger.info(
            f"Query complete in {total_time_ms:.2f}ms "
            f"(Retrieval: {retrieval_time_ms:.2f}ms, Re-rank: {rerank_time_ms:.2f}ms, Gen: {generation_time_ms:.2f}ms)"
        )

        return {
            "query": question,
            "answer": answer,
            "sources": formatted_sources,
            "retrieval_time_ms": round(retrieval_time_ms, 2),
            "rerank_time_ms": round(rerank_time_ms, 2),
            "generation_time_ms": round(generation_time_ms, 2),
            "total_time_ms": round(total_time_ms, 2),
            "reranker_used": use_reranker,
        }

    def get_stats(self) -> dict[str, Any]:
        """Retrieve system metrics and vector store statistics.

        Returns:
            dict[str, Any]: Statistics matching HealthResponse schema.
        """
        stats = self.vector_store.get_collection_stats()
        docs = self.list_documents()

        return {
            "status": "healthy",
            "total_documents": len(docs),
            "total_chunks": stats.get("count", 0),
            "embedding_model": self.settings.EMBEDDING_MODEL,
            "reranker_model": self.settings.RE_RANKER_MODEL,
            "llm_model": self.settings.LLM_MODEL,
            "collection_name": stats.get("collection_name", "rag_forge"),
            "persist_dir": stats.get("persist_dir", self.settings.CHROMA_PERSIST_DIR),
        }

    def list_documents(self) -> list[dict[str, Any]]:
        """List all unique ingested documents and their metadata.

        Returns:
            list[dict[str, Any]]: Document records matching DocumentInfo schema.
        """
        raw_docs = self.vector_store.list_documents()
        formatted: list[dict[str, Any]] = []

        for doc in raw_docs:
            meta = doc.get("metadata", {}) or {}
            source = doc.get("source", "unknown")
            file_name = meta.get("file_name") or meta.get("source_file") or Path(source).name
            file_type = meta.get("file_type") or Path(file_name).suffix.lower() or "unknown"
            num_chunks = doc.get("chunk_count", 0)
            ingested_at = (
                meta.get("upload_timestamp")
                or meta.get("ingested_at")
                or datetime.now().isoformat()
            )

            formatted.append(
                {
                    "file_name": file_name,
                    "file_type": file_type,
                    "num_chunks": num_chunks,
                    "ingested_at": ingested_at,
                }
            )

        return formatted

    def delete_document(self, source_file: str) -> int:
        """Delete all chunks for a document from the vector store.

        Args:
            source_file: Source file identifier or name.

        Returns:
            int: Number of deleted chunks.
        """
        logger.info(f"Deleting document: {source_file}")
        return self.vector_store.delete_document(source_file)

    def clear_all(self) -> None:
        """Clear all stored embeddings and documents in vector database."""
        logger.info("Clearing all vector database contents...")
        self.vector_store.clear_collection()


# Singleton instance
_pipeline_instance: RAGPipeline | None = None


def get_pipeline(settings: Settings | None = None) -> RAGPipeline:
    """Get or create the singleton RAGPipeline instance.

    Args:
        settings: Optional custom settings instance.

    Returns:
        RAGPipeline: Singleton RAGPipeline instance.
    """
    global _pipeline_instance
    if _pipeline_instance is None or settings is not None:
        _pipeline_instance = RAGPipeline(settings=settings)
    return _pipeline_instance
