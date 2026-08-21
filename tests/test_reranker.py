"""Tests for cross-encoder re-ranker."""

import os
import sys
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.core.reranker import ReRanker, get_reranker


@pytest.fixture(scope="module")
def reranker():
    """Create a ReRanker instance (module-scoped to avoid reloading model)."""
    return ReRanker("cross-encoder/ms-marco-MiniLM-L-6-v2")


@pytest.fixture
def sample_documents():
    """Sample retrieved documents to re-rank."""
    return [
        {"content": "Our pricing plans start at $99 per month.", "metadata": {"source_file": "pricing.txt", "chunk_index": 0}},
        {"content": "The refund policy for enterprise customers allows returns within 60 days.", "metadata": {"source_file": "policy.txt", "chunk_index": 0}},
        {"content": "Contact our sales team for custom enterprise solutions.", "metadata": {"source_file": "sales.txt", "chunk_index": 0}},
        {"content": "Consumer refund policy: 14 days from purchase date.", "metadata": {"source_file": "policy.txt", "chunk_index": 1}},
        {"content": "Company was founded in 2010 in San Francisco.", "metadata": {"source_file": "about.txt", "chunk_index": 0}},
    ]


class TestReRanker:
    """Tests for ReRanker class."""

    def test_rerank_returns_correct_count(self, reranker, sample_documents):
        """Test that re-ranking returns the requested top_k."""
        results = reranker.rerank("What is the enterprise refund policy?", sample_documents, top_k=3)
        assert len(results) == 3

    def test_rerank_has_scores(self, reranker, sample_documents):
        """Test that re-ranked results have relevance scores."""
        results = reranker.rerank("refund policy", sample_documents, top_k=3)
        for doc in results:
            assert "relevance_score" in doc
            assert isinstance(doc["relevance_score"], float)

    def test_rerank_improves_ordering(self, reranker, sample_documents):
        """Test that re-ranking puts the most relevant document first."""
        results = reranker.rerank("What is the enterprise refund policy?", sample_documents, top_k=3)
        # The enterprise refund policy doc should be ranked highest
        assert "refund" in results[0]["content"].lower() or "enterprise" in results[0]["content"].lower()

    def test_rerank_scores_descending(self, reranker, sample_documents):
        """Test that scores are in descending order."""
        results = reranker.rerank("pricing plans", sample_documents, top_k=5)
        scores = [doc["relevance_score"] for doc in results]
        assert scores == sorted(scores, reverse=True)

    def test_rerank_empty_documents(self, reranker):
        """Test re-ranking with no documents."""
        results = reranker.rerank("test query", [], top_k=3)
        assert results == []

    def test_rerank_preserves_metadata(self, reranker, sample_documents):
        """Test that re-ranking preserves document metadata."""
        results = reranker.rerank("pricing", sample_documents, top_k=3)
        for doc in results:
            assert "content" in doc
            assert "metadata" in doc
            assert "source_file" in doc["metadata"]

    def test_singleton_pattern(self):
        """Test that get_reranker returns same instance."""
        r1 = get_reranker()
        r2 = get_reranker()
        assert r1 is r2
