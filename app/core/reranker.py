"""Cross-encoder re-ranker for RAG Forge.

Uses a cross-encoder model to re-score and re-order retrieved documents
based on their relevance to the query. This is the key differentiator
that improves retrieval precision over basic vector search.
"""

from sentence_transformers import CrossEncoder
from app.utils.logger import get_logger

logger = get_logger(__name__)


class ReRanker:
    """Cross-encoder based re-ranker for two-stage retrieval."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        """Initialize the cross-encoder re-ranker.
        
        Args:
            model_name: Name of the cross-encoder model.
        """
        logger.info(f"Loading re-ranker model: {model_name}")
        self.model = CrossEncoder(model_name)
        self.model_name = model_name
        logger.info("Re-ranker model loaded successfully.")

    def rerank(self, query: str, documents: list[dict], top_k: int = 5) -> list[dict]:
        """Re-rank documents based on relevance to the query.
        
        Args:
            query: The user's question.
            documents: List of dicts with 'content' and 'metadata' keys
                      (output from vector_store.similarity_search).
            top_k: Number of top documents to return after re-ranking.
            
        Returns:
            Top-k documents sorted by relevance score (highest first).
            Each dict has 'content', 'metadata', and 'relevance_score' keys.
        """
        if not documents:
            logger.warning("No documents to re-rank.")
            return []

        # Create (query, document) pairs for the cross-encoder
        pairs = [(query, doc["content"]) for doc in documents]
        
        # Score all pairs
        scores = self.model.predict(pairs)
        
        # Attach scores to documents
        scored_docs = []
        for doc, score in zip(documents, scores):
            scored_doc = doc.copy()
            scored_doc["relevance_score"] = float(score)
            scored_docs.append(scored_doc)
        
        # Sort by relevance score (descending) and return top-k
        scored_docs.sort(key=lambda x: x["relevance_score"], reverse=True)
        
        top_docs = scored_docs[:top_k]
        
        logger.info(
            f"Re-ranked {len(documents)} documents -> top {len(top_docs)}. "
            f"Score range: {top_docs[-1]['relevance_score']:.4f} to {top_docs[0]['relevance_score']:.4f}"
        )
        
        return top_docs


# Singleton instance
_reranker_instance: ReRanker | None = None


def get_reranker(model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2") -> ReRanker:
    """Get or create the singleton re-ranker instance."""
    global _reranker_instance
    if _reranker_instance is None or _reranker_instance.model_name != model_name:
        _reranker_instance = ReRanker(model_name)
    return _reranker_instance
