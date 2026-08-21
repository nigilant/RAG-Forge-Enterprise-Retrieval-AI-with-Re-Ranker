"""Embedding model wrapper for RAG Forge.

Provides a singleton embedding function using Sentence-Transformers,
compatible with ChromaDB's embedding interface.
"""

from chromadb.api.types import Documents, EmbeddingFunction, Embeddings
from sentence_transformers import SentenceTransformer

from app.utils.logger import get_logger

logger = get_logger(__name__)


class SentenceTransformerEmbedding(EmbeddingFunction):
    """ChromaDB-compatible embedding function using Sentence-Transformers."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        """Initialize the embedding model.

        Args:
            model_name: Name of the sentence-transformers model to use.
        """
        logger.info(f"Loading embedding model: {model_name}")
        self.model = SentenceTransformer(model_name)
        self.model_name = model_name
        logger.info(
            f"Embedding model loaded. Dimension: {self.model.get_sentence_embedding_dimension()}"
        )

    def __call__(self, input: Documents) -> Embeddings:
        """Generate embeddings for a list of documents.

        Args:
            input: List of text strings to embed.

        Returns:
            List of embedding vectors.
        """
        embeddings = self.model.encode(input, show_progress_bar=False).tolist()
        return embeddings

    @property
    def dimension(self) -> int:
        """Return the embedding dimension."""
        return self.model.get_sentence_embedding_dimension()


# Singleton instance
_embedding_instance: SentenceTransformerEmbedding | None = None


def get_embedding_function(
    model_name: str = "all-MiniLM-L6-v2",
) -> SentenceTransformerEmbedding:
    """Get or create the singleton embedding function.

    Args:
        model_name: Name of the sentence-transformers model.

    Returns:
        The embedding function instance.
    """
    global _embedding_instance
    if _embedding_instance is None or _embedding_instance.model_name != model_name:
        _embedding_instance = SentenceTransformerEmbedding(model_name)
    return _embedding_instance
