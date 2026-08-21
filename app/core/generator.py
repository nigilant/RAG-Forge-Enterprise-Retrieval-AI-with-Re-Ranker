"""LLM response generation module for RAG Forge using Google Gemini.

Constructs grounded prompts using retrieved and re-ranked context chunks,
enforcing strict source citations and avoiding hallucinations.
"""

import os
from pathlib import Path
from typing import Any

from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

from app.config import get_settings
from app.utils.logger import get_logger

logger = get_logger(__name__)

SYSTEM_PROMPT = """You are RAG Forge, an enterprise-grade AI assistant. Your task is to answer the user's question accurately and concisely based ONLY on the provided context below.

Strict Guidelines:
1. Answer the question using ONLY information directly stated in the context.
2. If the context does not contain enough information to answer the question, clearly state: "I don't have enough information in the provided context to answer this question."
3. Cite the relevant source(s) (file name and page number if available) for every factual claim or key point you make.
4. Do not make assumptions, extrapolate, or bring in outside knowledge that is not supported by the context.
5. Present your answer in a clear, well-structured format (using bullet points or sections where appropriate)."""

HUMAN_PROMPT = """Context:
{context}

Question: {question}

Answer:"""


class ResponseGenerator:
    """Generates grounded answers from retrieved context chunks using Google Gemini."""

    def __init__(
        self,
        google_api_key: str = "",
        model_name: str = "gemini-3.6-flash",
        temperature: float = 0.3,
    ) -> None:
        """Initialize the response generator.

        Args:
            google_api_key: Google Gemini API key. If empty, falls back to settings/environment.
            model_name: Gemini model name (e.g., 'gemini-3.6-flash').
            temperature: Sampling temperature for generation.
        """
        self.model_name = model_name
        self.temperature = temperature
        self.google_api_key = (
            google_api_key
            or get_settings().GOOGLE_API_KEY
            or os.environ.get("GOOGLE_API_KEY", "")
        )

        self.llm: ChatGoogleGenerativeAI | None = None
        if self.google_api_key:
            self._init_llm()
        else:
            logger.warning(
                "ResponseGenerator initialized without GOOGLE_API_KEY. "
                "API key must be provided before generating answers."
            )

    def _init_llm(self) -> None:
        """Initialize the ChatGoogleGenerativeAI client."""
        logger.info(f"Initializing ChatGoogleGenerativeAI with model: {self.model_name}")
        self.llm = ChatGoogleGenerativeAI(
            model=self.model_name,
            google_api_key=self.google_api_key,
            temperature=self.temperature,
        )

    def _format_context(self, chunks: list[dict[str, Any]]) -> str:
        """Format retrieved context chunks into a structured string for prompt insertion.

        Args:
            chunks: List of document chunk dictionaries containing 'content' and 'metadata'.

        Returns:
            str: Formatted context string with source and page annotations.
        """
        if not chunks:
            return "No context provided."

        formatted_chunks: list[str] = []
        for i, chunk in enumerate(chunks, start=1):
            content = str(chunk.get("content", "")).strip()
            metadata = chunk.get("metadata", {}) or {}

            # Extract source name and page info
            source_raw = metadata.get("source") or metadata.get("file_name") or metadata.get("filename") or "Unknown"
            source_name = Path(str(source_raw)).name if source_raw != "Unknown" else "Unknown"

            page = metadata.get("page")
            if page is None:
                page = metadata.get("page_number", "N/A")

            header = f"[Chunk {i}] [Source: {source_name}, Page: {page}]"
            formatted_chunks.append(f"{header}\n{content}")

        return "\n\n---\n\n".join(formatted_chunks)

    def generate(self, query: str, context_chunks: list[dict[str, Any]]) -> str:
        """Generate a grounded answer to the query given retrieved context chunks.

        Args:
            query: The user's question.
            context_chunks: List of retrieved (and re-ranked) chunk dictionaries.

        Returns:
            str: Generated answer from the LLM.
        """
        try:
            if not context_chunks:
                logger.info("No context chunks provided for query generation.")
                return "I don't have enough information in the provided context to answer this question."

            # Ensure LLM is initialized
            if self.llm is None:
                self.google_api_key = (
                    self.google_api_key
                    or get_settings().GOOGLE_API_KEY
                    or os.environ.get("GOOGLE_API_KEY", "")
                )
                if not self.google_api_key:
                    error_msg = (
                        "Error: Google API key is not configured. "
                        "Please provide GOOGLE_API_KEY in your .env file or environment."
                    )
                    logger.error(error_msg)
                    return error_msg
                self._init_llm()

            context_str = self._format_context(context_chunks)

            prompt = ChatPromptTemplate.from_messages(
                [
                    ("system", SYSTEM_PROMPT),
                    ("human", HUMAN_PROMPT),
                ]
            )

            chain = prompt | self.llm
            logger.info(
                f"Generating answer for query: '{query[:60]}...' using {len(context_chunks)} chunks"
            )

            response = chain.invoke({"context": context_str, "question": query})

            if isinstance(response.content, str):
                answer = response.content.strip()
            elif isinstance(response.content, list):
                # Handle potential multi-part / structured content in LangChain responses
                parts: list[str] = []
                for item in response.content:
                    if isinstance(item, str):
                        parts.append(item)
                    elif isinstance(item, dict) and "text" in item:
                        parts.append(str(item["text"]))
                    else:
                        parts.append(str(item))
                answer = "".join(parts).strip()
            else:
                answer = str(response.content).strip()

            logger.info("Response successfully generated.")
            return answer

        except Exception as e:
            logger.error(f"Error during response generation: {e}", exc_info=True)
            return f"Error generating response: {str(e)}"


# Singleton instance
_generator_instance: ResponseGenerator | None = None


def get_generator(
    google_api_key: str | None = None,
    model_name: str = "gemini-3.6-flash",
    temperature: float = 0.3,
) -> ResponseGenerator:
    """Get or create the singleton ResponseGenerator instance.

    Args:
        google_api_key: Optional Gemini API key.
        model_name: Gemini model name.
        temperature: Generation temperature.

    Returns:
        ResponseGenerator: Singleton generator instance.
    """
    global _generator_instance
    settings = get_settings()
    api_key = (
        google_api_key
        if google_api_key is not None
        else settings.GOOGLE_API_KEY
    )
    model = model_name or settings.LLM_MODEL
    temp = temperature if temperature is not None else settings.LLM_TEMPERATURE

    if (
        _generator_instance is None
        or (api_key and _generator_instance.google_api_key != api_key)
        or _generator_instance.model_name != model
        or _generator_instance.temperature != temp
    ):
        _generator_instance = ResponseGenerator(
            google_api_key=api_key,
            model_name=model,
            temperature=temp,
        )
    return _generator_instance
