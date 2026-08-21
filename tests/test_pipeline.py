"""End-to-end tests for the RAG pipeline."""

import os
import sys
import tempfile
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class TestPipelineIntegration:
    """Integration tests for the full RAG pipeline.
    
    Note: These tests require a valid GOOGLE_API_KEY environment variable.
    They are marked with @pytest.mark.integration and skipped if the key is not set.
    """

    @pytest.fixture
    def sample_txt_file(self, tmp_path):
        """Create a sample document for testing."""
        content = (
            "RAG Forge Company Policy Document.\n\n"
            "Section 1: Refund Policy\n"
            "Enterprise customers are eligible for a full refund within 60 days of purchase. "
            "Consumer customers have a 14-day refund window. "
            "All refund requests must be submitted through the support portal.\n\n"
            "Section 2: Pricing\n"
            "Basic plan: $99/month. Professional plan: $299/month. "
            "Enterprise plan: Custom pricing based on organization size.\n\n"
            "Section 3: Support\n"
            "Enterprise customers get 24/7 priority support. "
            "Basic and Professional plans include business hours support only."
        )
        file_path = tmp_path / "company_policy.txt"
        file_path.write_text(content)
        return str(file_path)

    @pytest.mark.skipif(
        not os.environ.get("GOOGLE_API_KEY"),
        reason="GOOGLE_API_KEY not set"
    )
    def test_full_pipeline(self, sample_txt_file):
        """Test complete ingest -> query flow."""
        from app.core.rag_pipeline import RAGPipeline
        from app.config import Settings

        settings = Settings(
            GOOGLE_API_KEY=os.environ["GOOGLE_API_KEY"],
            CHROMA_PERSIST_DIR=tempfile.mkdtemp(),
            CHUNK_SIZE=200,
            CHUNK_OVERLAP=50,
        )
        pipeline = RAGPipeline(settings=settings)

        # Ingest
        result = pipeline.ingest_document(sample_txt_file)
        assert result["num_chunks"] > 0

        # Query
        response = pipeline.query("What is the enterprise refund policy?")
        assert "answer" in response
        assert len(response["sources"]) > 0
        assert response["retrieval_time_ms"] > 0
        assert response["reranker_used"] is True

        # Cleanup
        pipeline.clear_all()

    @pytest.mark.skipif(
        not os.environ.get("GOOGLE_API_KEY"),
        reason="GOOGLE_API_KEY not set"
    )
    def test_compare_with_without_reranker(self, sample_txt_file):
        """Test that the pipeline works both with and without re-ranker."""
        from app.core.rag_pipeline import RAGPipeline
        from app.config import Settings

        settings = Settings(
            GOOGLE_API_KEY=os.environ["GOOGLE_API_KEY"],
            CHROMA_PERSIST_DIR=tempfile.mkdtemp(),
        )
        pipeline = RAGPipeline(settings=settings)
        pipeline.ingest_document(sample_txt_file)

        with_reranker = pipeline.query("refund policy", use_reranker=True)
        without_reranker = pipeline.query("refund policy", use_reranker=False)

        assert with_reranker["reranker_used"] is True
        assert without_reranker["reranker_used"] is False
        assert with_reranker["rerank_time_ms"] > without_reranker["rerank_time_ms"]

        pipeline.clear_all()
