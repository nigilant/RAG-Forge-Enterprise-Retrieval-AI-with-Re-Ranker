"""Tests for vector store retrieval."""

import os
import sys
import shutil
import tempfile
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from langchain_core.documents import Document
from app.core.vector_store import VectorStore
from app.core.embeddings import get_embedding_function


@pytest.fixture
def temp_chroma_dir():
    """Create a temporary directory for ChromaDB."""
    tmpdir = tempfile.mkdtemp()
    yield tmpdir
    shutil.rmtree(tmpdir, ignore_errors=True)


@pytest.fixture
def vector_store(temp_chroma_dir):
    """Create a VectorStore with temporary storage."""
    embedding_fn = get_embedding_function("all-MiniLM-L6-v2")
    return VectorStore(
        persist_dir=temp_chroma_dir,
        collection_name="test_collection",
        embedding_function=embedding_fn,
    )


@pytest.fixture
def sample_documents():
    """Create sample LangChain documents."""
    return [
        Document(
            page_content="The refund policy allows returns within 30 days of purchase.",
            metadata={"source_file": "policy.txt", "file_type": ".txt", "chunk_index": 0, "upload_timestamp": "2024-01-01T00:00:00"},
        ),
        Document(
            page_content="Enterprise customers get extended 60-day return windows.",
            metadata={"source_file": "policy.txt", "file_type": ".txt", "chunk_index": 1, "upload_timestamp": "2024-01-01T00:00:00"},
        ),
        Document(
            page_content="Our pricing plans start at $99 per month for basic tier.",
            metadata={"source_file": "pricing.txt", "file_type": ".txt", "chunk_index": 0, "upload_timestamp": "2024-01-01T00:00:00"},
        ),
    ]


class TestVectorStore:
    """Tests for VectorStore class."""

    def test_add_documents(self, vector_store, sample_documents):
        """Test adding documents to the store."""
        count = vector_store.add_documents(sample_documents)
        assert count == 3

    def test_similarity_search(self, vector_store, sample_documents):
        """Test semantic similarity search."""
        vector_store.add_documents(sample_documents)
        results = vector_store.similarity_search("What is the refund policy?", top_k=2)
        assert len(results) == 2
        assert "content" in results[0]
        assert "metadata" in results[0]

    def test_search_relevance(self, vector_store, sample_documents):
        """Test that search returns relevant results first."""
        vector_store.add_documents(sample_documents)
        results = vector_store.similarity_search("refund return policy", top_k=3)
        # The refund-related docs should rank higher than pricing
        top_content = results[0]["content"].lower()
        assert "refund" in top_content or "return" in top_content

    def test_collection_stats(self, vector_store, sample_documents):
        """Test getting collection statistics."""
        vector_store.add_documents(sample_documents)
        stats = vector_store.get_collection_stats()
        assert stats["count"] == 3

    def test_delete_document(self, vector_store, sample_documents):
        """Test deleting a specific document's chunks."""
        vector_store.add_documents(sample_documents)
        deleted = vector_store.delete_document("pricing.txt")
        assert deleted >= 1
        stats = vector_store.get_collection_stats()
        assert stats["count"] == 2

    def test_clear_collection(self, vector_store, sample_documents):
        """Test clearing all documents."""
        vector_store.add_documents(sample_documents)
        vector_store.clear_collection()
        stats = vector_store.get_collection_stats()
        assert stats["count"] == 0

    def test_empty_search(self, vector_store):
        """Test searching an empty store."""
        results = vector_store.similarity_search("test query", top_k=5)
        assert len(results) == 0
