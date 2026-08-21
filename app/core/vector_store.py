"""Vector store implementation for RAG Forge using ChromaDB.

Provides persistent vector storage, indexing, similarity search,
and document management for enterprise RAG workflows.
"""

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import chromadb
from chromadb.api.types import EmbeddingFunction
from langchain_core.documents import Document

from app.core.embeddings import get_embedding_function
from app.utils.logger import get_logger

logger = get_logger(__name__)


class VectorStore:
    """ChromaDB-backed vector database wrapper for document chunk indexing and search."""

    def __init__(
        self,
        persist_dir: str = "data/chroma_db",
        collection_name: str = "rag_forge",
        embedding_function: EmbeddingFunction | None = None,
    ) -> None:
        """Initialize ChromaDB PersistentClient and collection.

        Args:
            persist_dir: Directory path for ChromaDB persistent storage.
            collection_name: Name of the collection to manage.
            embedding_function: Embedding function instance. If None, uses default SentenceTransformer embedding.
        """
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name

        self.embedding_function = (
            embedding_function
            if embedding_function is not None
            else get_embedding_function()
        )

        logger.info(
            f"Initializing ChromaDB client at '{self.persist_dir}' with collection '{collection_name}'"
        )
        self.client = chromadb.PersistentClient(path=str(self.persist_dir))
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            embedding_function=self.embedding_function,
        )
        logger.info(
            f"Collection '{collection_name}' ready with {self.collection.count()} items."
        )

    @staticmethod
    def _sanitize_metadata(
        metadata: dict[str, Any],
    ) -> dict[str, str | int | float | bool]:
        """Sanitize metadata dictionary for ChromaDB compatibility.

        ChromaDB only accepts str, int, float, bool metadata values.

        Args:
            metadata: Raw metadata dictionary.

        Returns:
            dict[str, str | int | float | bool]: Sanitized metadata dictionary.
        """
        sanitized: dict[str, str | int | float | bool] = {}
        for key, value in metadata.items():
            if value is None:
                continue
            if isinstance(value, (str, int, float, bool)):
                sanitized[str(key)] = value
            elif isinstance(value, (list, dict, tuple)):
                sanitized[str(key)] = json.dumps(value)
            else:
                sanitized[str(key)] = str(value)
        return sanitized

    def add_documents(
        self,
        documents: list[Document],
        batch_size: int = 500,
    ) -> int:
        """Add a list of LangChain Document objects to ChromaDB.

        Extracts texts, sanitizes metadata, and generates deterministic unique IDs.

        Args:
            documents: List of Document objects to add.
            batch_size: Batch size for chunked insertion.

        Returns:
            int: Total number of documents/chunks added.
        """
        if not documents:
            logger.warning("No documents provided to add.")
            return 0

        try:
            texts: list[str] = []
            metadatas: list[dict[str, str | int | float | bool]] = []
            ids: list[str] = []

            for i, doc in enumerate(documents):
                texts.append(doc.page_content)
                clean_meta = self._sanitize_metadata(doc.metadata)
                metadatas.append(clean_meta)

                source = str(doc.metadata.get("source", "unknown"))
                chunk_idx = doc.metadata.get("chunk_index", i)
                doc_id = hashlib.sha256(
                    f"{source}_{chunk_idx}_{doc.page_content}".encode("utf-8")
                ).hexdigest()
                ids.append(doc_id)

            total_added = 0
            for start_idx in range(0, len(texts), batch_size):
                end_idx = start_idx + batch_size
                self.collection.upsert(
                    ids=ids[start_idx:end_idx],
                    documents=texts[start_idx:end_idx],
                    metadatas=metadatas[start_idx:end_idx],
                )
                total_added += len(ids[start_idx:end_idx])

            logger.info(
                f"Successfully added/updated {total_added} chunks in collection '{self.collection_name}'."
            )
            return total_added
        except Exception as e:
            logger.error(f"Error adding documents to vector store: {e}", exc_info=True)
            raise

    def similarity_search(
        self,
        query: str,
        top_k: int = 20,
    ) -> list[dict[str, Any]]:
        """Search for most similar document chunks to the query.

        Args:
            query: Query string to search for.
            top_k: Number of nearest neighbors to retrieve.

        Returns:
            list[dict[str, Any]]: List of dictionaries containing content, metadata, and distance.
        """
        try:
            total_count = self.collection.count()
            if total_count == 0:
                logger.warning("Vector store is empty. Returning empty search results.")
                return []

            n_results = min(top_k, total_count)
            results = self.collection.query(
                query_texts=[query],
                n_results=n_results,
                include=["documents", "metadatas", "distances"],
            )

            formatted_results: list[dict[str, Any]] = []
            documents = results.get("documents", [[]])[0]
            metadatas = results.get("metadatas", [[]])[0]
            distances = results.get("distances", [[]])[0]
            ids = results.get("ids", [[]])[0]

            for i in range(len(documents)):
                formatted_results.append(
                    {
                        "id": ids[i] if i < len(ids) else None,
                        "content": documents[i],
                        "metadata": metadatas[i] if i < len(metadatas) else {},
                        "distance": distances[i] if i < len(distances) else 0.0,
                    }
                )

            logger.info(
                f"Retrieved {len(formatted_results)} results for query '{query[:50]}...'"
            )
            return formatted_results
        except Exception as e:
            logger.error(f"Error during similarity search: {e}", exc_info=True)
            raise

    def get_collection_stats(self) -> dict[str, Any]:
        """Get statistics about the ChromaDB collection.

        Returns:
            dict[str, Any]: Collection stats including document count and collection name.
        """
        try:
            count = self.collection.count()
            return {
                "collection_name": self.collection_name,
                "count": count,
                "persist_dir": str(self.persist_dir),
            }
        except Exception as e:
            logger.error(f"Error getting collection stats: {e}", exc_info=True)
            return {
                "collection_name": self.collection_name,
                "count": 0,
                "persist_dir": str(self.persist_dir),
                "error": str(e),
            }

    def delete_document(self, source_file: str) -> int:
        """Delete all chunks belonging to a specific source document.

        Args:
            source_file: The source identifier/path of the document to delete.

        Returns:
            int: Number of chunks deleted.
        """
        try:
            records = self.collection.get(where={"source": source_file})
            ids_to_delete = records.get("ids", [])

            if not ids_to_delete:
                logger.info(f"No chunks found for document: {source_file}")
                return 0

            self.collection.delete(ids=ids_to_delete)
            logger.info(
                f"Deleted {len(ids_to_delete)} chunks for document: {source_file}"
            )
            return len(ids_to_delete)
        except Exception as e:
            logger.error(f"Error deleting document {source_file}: {e}", exc_info=True)
            raise

    def clear_collection(self) -> None:
        """Delete and recreate the ChromaDB collection."""
        try:
            self.client.delete_collection(name=self.collection_name)
            logger.info(f"Deleted collection: {self.collection_name}")
        except Exception as e:
            logger.warning(f"Collection deletion warning: {e}")

        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            embedding_function=self.embedding_function,
        )
        logger.info(f"Recreated collection: {self.collection_name}")

    def list_documents(self) -> list[dict[str, Any]]:
        """List all unique documents in the vector store with chunk count and metadata.

        Returns:
            list[dict[str, Any]]: List of document records containing source, chunk_count, and metadata.
        """
        try:
            results = self.collection.get(include=["metadatas"])
            metadatas = results.get("metadatas", [])
            if not metadatas:
                return []

            doc_groups: dict[str, dict[str, Any]] = {}
            for meta in metadatas:
                if not meta:
                    continue
                source = str(meta.get("source", meta.get("file_name", "unknown")))
                if source not in doc_groups:
                    doc_groups[source] = {
                        "source": source,
                        "chunk_count": 0,
                        "metadata": {
                            k: v
                            for k, v in meta.items()
                            if k not in ("chunk_index", "start_index")
                        },
                    }
                doc_groups[source]["chunk_count"] += 1

            return list(doc_groups.values())
        except Exception as e:
            logger.error(f"Error listing documents: {e}", exc_info=True)
            return []
