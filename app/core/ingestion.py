"""Document ingestion and chunking module for RAG Forge.

Supports PDF, DOCX, TXT, Markdown, HTML, and CSV file formats.
"""

import csv
from datetime import datetime, timezone
import os
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup
import docx
import pymupdf  # PyMuPDF

try:
    from langchain_core.documents import Document
except ImportError:
    from langchain.schema import Document  # type: ignore

try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError:
    from langchain.text_splitter import RecursiveCharacterTextSplitter  # type: ignore

from app.utils.logger import logger

# Supported file extensions
SUPPORTED_EXTENSIONS: tuple[str, ...] = (
    ".pdf",
    ".docx",
    ".txt",
    ".md",
    ".html",
    ".htm",
    ".csv",
)


class DocumentIngestor:
    """Handles loading, parsing, and chunking documents across various formats."""

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200) -> None:
        """Initialize the DocumentIngestor with chunking parameters.

        Args:
            chunk_size: Maximum character length for each document chunk.
            chunk_overlap: Number of overlapping characters between adjacent chunks.
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
            is_separator_regex=False,
        )
        logger.info(
            f"DocumentIngestor initialized (chunk_size={chunk_size}, chunk_overlap={chunk_overlap})"
        )

    def ingest(self, file_path: str) -> list[Document]:
        """Ingest a file, extract its content, and split it into chunks.

        Detects file type based on extension, parses the document, and attaches
        standardized metadata to each resulting chunk.

        Args:
            file_path: Path to the target document.

        Returns:
            List of LangChain Document objects with content and metadata.

        Raises:
            FileNotFoundError: If the file does not exist.
            ValueError: If the file format is unsupported.
        """
        path = Path(file_path)
        if not path.exists():
            error_msg = f"File not found: {file_path}"
            logger.error(error_msg)
            raise FileNotFoundError(error_msg)

        extension = path.suffix.lower()
        if extension not in SUPPORTED_EXTENSIONS:
            error_msg = (
                f"Unsupported file extension '{extension}'. "
                f"Supported extensions: {', '.join(SUPPORTED_EXTENSIONS)}"
            )
            logger.error(error_msg)
            raise ValueError(error_msg)

        source_file = path.name
        upload_timestamp = datetime.now(timezone.utc).isoformat()
        file_type = extension.lstrip(".")
        if file_type == "htm":
            file_type = "html"

        logger.info(f"Ingesting file '{source_file}' (type: {file_type}) from {file_path}")

        try:
            if extension == ".pdf":
                pages = self._load_pdf(str(path))
                all_chunks: list[Document] = []
                current_chunk_idx = 0
                for page_text, page_number in pages:
                    page_meta: dict[str, Any] = {
                        "source_file": source_file,
                        "file_type": file_type,
                        "page_number": page_number,
                        "upload_timestamp": upload_timestamp,
                    }
                    chunks = self._chunk_text(
                        page_text, page_meta, start_chunk_idx=current_chunk_idx
                    )
                    all_chunks.extend(chunks)
                    current_chunk_idx += len(chunks)
            else:
                if extension == ".docx":
                    text = self._load_docx(str(path))
                elif extension == ".txt":
                    text = self._load_txt(str(path))
                elif extension == ".md":
                    text = self._load_markdown(str(path))
                elif extension in (".html", ".htm"):
                    text = self._load_html(str(path))
                elif extension == ".csv":
                    text = self._load_csv(str(path))
                else:
                    raise ValueError(f"Unhandled file extension: {extension}")

                base_meta: dict[str, Any] = {
                    "source_file": source_file,
                    "file_type": file_type,
                    "page_number": None,
                    "upload_timestamp": upload_timestamp,
                }
                all_chunks = self._chunk_text(text, base_meta, start_chunk_idx=0)

            logger.info(
                f"Successfully ingested '{source_file}': created {len(all_chunks)} chunks"
            )
            return all_chunks

        except Exception as e:
            logger.error(f"Failed to ingest file '{file_path}': {e}", exc_info=True)
            raise

    def _load_pdf(self, file_path: str) -> list[tuple[str, int]]:
        """Extract text from a PDF file page by page using PyMuPDF (pymupdf).

        Args:
            file_path: Path to the PDF file.

        Returns:
            List of tuples containing (page_text, page_number) with 1-based page numbering.
        """
        pages: list[tuple[str, int]] = []
        try:
            with pymupdf.open(file_path) as doc:
                for page_num in range(len(doc)):
                    page = doc[page_num]
                    text = page.get_text()
                    if text and text.strip():
                        pages.append((text.strip(), page_num + 1))
            logger.info(f"Loaded {len(pages)} non-empty pages from PDF: {file_path}")
            return pages
        except Exception as e:
            logger.error(f"Error loading PDF '{file_path}': {e}", exc_info=True)
            raise

    def _load_docx(self, file_path: str) -> str:
        """Extract text from a DOCX file using python-docx.

        Args:
            file_path: Path to the DOCX file.

        Returns:
            Extracted text content from paragraphs and tables.
        """
        try:
            doc = docx.Document(file_path)
            content_parts: list[str] = []

            for paragraph in doc.paragraphs:
                text = paragraph.text.strip()
                if text:
                    content_parts.append(text)

            for table in doc.tables:
                for row in table.rows:
                    row_cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                    if row_cells:
                        content_parts.append(" | ".join(row_cells))

            full_text = "\n\n".join(content_parts)
            logger.info(f"Loaded DOCX '{file_path}' ({len(full_text)} chars)")
            return full_text
        except Exception as e:
            logger.error(f"Error loading DOCX '{file_path}': {e}", exc_info=True)
            raise

    def _load_txt(self, file_path: str) -> str:
        """Extract text from a plain text file.

        Args:
            file_path: Path to the TXT file.

        Returns:
            Content of the text file.
        """
        try:
            with open(file_path, "r", encoding="utf-8", errors="replace") as f:
                content = f.read()
            logger.info(f"Loaded TXT '{file_path}' ({len(content)} chars)")
            return content
        except Exception as e:
            logger.error(f"Error loading TXT '{file_path}': {e}", exc_info=True)
            raise

    def _load_markdown(self, file_path: str) -> str:
        """Extract text from a Markdown file.

        Args:
            file_path: Path to the Markdown file.

        Returns:
            Content of the Markdown file.
        """
        try:
            with open(file_path, "r", encoding="utf-8", errors="replace") as f:
                content = f.read()
            logger.info(f"Loaded Markdown '{file_path}' ({len(content)} chars)")
            return content
        except Exception as e:
            logger.error(f"Error loading Markdown '{file_path}': {e}", exc_info=True)
            raise

    def _load_html(self, file_path: str) -> str:
        """Extract clean text from an HTML file using BeautifulSoup.

        Args:
            file_path: Path to the HTML file.

        Returns:
            Extracted text content with markup removed.
        """
        try:
            with open(file_path, "r", encoding="utf-8", errors="replace") as f:
                html_content = f.read()

            soup = BeautifulSoup(html_content, "html.parser")
            for script_or_style in soup(["script", "style", "meta", "noscript", "header", "footer"]):
                script_or_style.extract()

            text = soup.get_text(separator="\n")
            lines = [line.strip() for line in text.splitlines() if line.strip()]
            clean_text = "\n".join(lines)
            logger.info(f"Loaded HTML '{file_path}' ({len(clean_text)} chars)")
            return clean_text
        except Exception as e:
            logger.error(f"Error loading HTML '{file_path}': {e}", exc_info=True)
            raise

    def _load_csv(self, file_path: str) -> str:
        """Extract text from a CSV file.

        Args:
            file_path: Path to the CSV file.

        Returns:
            Textual representation of CSV rows.
        """
        try:
            rows: list[str] = []
            with open(file_path, "r", encoding="utf-8", errors="replace", newline="") as f:
                reader = csv.reader(f)
                header: list[str] | None = None
                for row_idx, row in enumerate(reader):
                    cleaned = [cell.strip() for cell in row]
                    if not any(cleaned):
                        continue
                    if row_idx == 0:
                        header = cleaned
                        rows.append(f"Header: {', '.join(cleaned)}")
                    else:
                        if header and len(header) == len(cleaned):
                            row_str = ", ".join(
                                f"{h}: {c}" for h, c in zip(header, cleaned) if c
                            )
                            rows.append(row_str)
                        else:
                            rows.append(", ".join(cleaned))

            content = "\n".join(rows)
            logger.info(f"Loaded CSV '{file_path}' ({len(rows)} rows, {len(content)} chars)")
            return content
        except Exception as e:
            logger.error(f"Error loading CSV '{file_path}': {e}", exc_info=True)
            raise

    def _chunk_text(
        self,
        text: str,
        metadata: dict[str, Any],
        start_chunk_idx: int = 0,
    ) -> list[Document]:
        """Split text into chunks and attach metadata to each chunk.

        Args:
            text: Text to split.
            metadata: Base metadata dictionary.
            start_chunk_idx: Starting index for chunk numbering.

        Returns:
            List of Document objects with assigned chunk index metadata.
        """
        if not text or not text.strip():
            return []

        chunks = self.text_splitter.split_text(text)
        documents: list[Document] = []

        for idx, chunk_text in enumerate(chunks):
            chunk_metadata = {
                **metadata,
                "chunk_index": start_chunk_idx + idx,
            }
            documents.append(
                Document(
                    page_content=chunk_text,
                    metadata=chunk_metadata,
                )
            )

        return documents
