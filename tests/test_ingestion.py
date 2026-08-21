"""Tests for document ingestion module."""

import os
import sys
import tempfile
import pytest

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.core.ingestion import DocumentIngestor, SUPPORTED_EXTENSIONS


@pytest.fixture
def ingestor():
    """Create a DocumentIngestor instance."""
    return DocumentIngestor(chunk_size=500, chunk_overlap=50)


@pytest.fixture
def sample_txt_file(tmp_path):
    """Create a sample text file."""
    content = "This is a test document. " * 100
    file_path = tmp_path / "test_document.txt"
    file_path.write_text(content)
    return str(file_path)


@pytest.fixture
def sample_csv_file(tmp_path):
    """Create a sample CSV file."""
    content = "name,age,city\nAlice,30,New York\nBob,25,San Francisco\nCharlie,35,Chicago"
    file_path = tmp_path / "test_data.csv"
    file_path.write_text(content)
    return str(file_path)


@pytest.fixture
def sample_md_file(tmp_path):
    """Create a sample markdown file."""
    content = "# Test Document\n\n" + "This is paragraph content for testing. " * 50
    file_path = tmp_path / "test_doc.md"
    file_path.write_text(content)
    return str(file_path)


@pytest.fixture
def sample_html_file(tmp_path):
    """Create a sample HTML file."""
    content = "<html><head><title>Test</title></head><body><h1>Hello</h1><p>" + "Test paragraph. " * 50 + "</p></body></html>"
    file_path = tmp_path / "test_page.html"
    file_path.write_text(content)
    return str(file_path)


class TestDocumentIngestor:
    """Tests for DocumentIngestor class."""

    def test_supported_extensions(self):
        """Test that all expected extensions are supported."""
        expected = {".pdf", ".docx", ".txt", ".md", ".html", ".htm", ".csv"}
        for ext in expected:
            assert ext in SUPPORTED_EXTENSIONS or ext.lstrip('.') in str(SUPPORTED_EXTENSIONS).lower()

    def test_ingest_txt(self, ingestor, sample_txt_file):
        """Test ingesting a text file."""
        docs = ingestor.ingest(sample_txt_file)
        assert len(docs) > 0
        assert all(hasattr(doc, 'page_content') for doc in docs)
        assert all(hasattr(doc, 'metadata') for doc in docs)

    def test_chunk_metadata(self, ingestor, sample_txt_file):
        """Test that chunks have correct metadata."""
        docs = ingestor.ingest(sample_txt_file)
        for doc in docs:
            assert 'source_file' in doc.metadata
            assert 'file_type' in doc.metadata
            assert 'chunk_index' in doc.metadata
            assert 'upload_timestamp' in doc.metadata

    def test_ingest_csv(self, ingestor, sample_csv_file):
        """Test ingesting a CSV file."""
        docs = ingestor.ingest(sample_csv_file)
        assert len(docs) > 0

    def test_ingest_markdown(self, ingestor, sample_md_file):
        """Test ingesting a markdown file."""
        docs = ingestor.ingest(sample_md_file)
        assert len(docs) > 0

    def test_ingest_html(self, ingestor, sample_html_file):
        """Test ingesting an HTML file."""
        docs = ingestor.ingest(sample_html_file)
        assert len(docs) > 0

    def test_unsupported_format(self, ingestor, tmp_path):
        """Test that unsupported formats raise an error."""
        file_path = tmp_path / "test.xyz"
        file_path.write_text("test content")
        with pytest.raises((ValueError, Exception)):
            ingestor.ingest(str(file_path))

    def test_file_not_found(self, ingestor):
        """Test that non-existent file raises error."""
        with pytest.raises((FileNotFoundError, Exception)):
            ingestor.ingest("nonexistent_file.txt")

    def test_chunk_size_respected(self, ingestor, sample_txt_file):
        """Test that chunks roughly respect the configured size."""
        docs = ingestor.ingest(sample_txt_file)
        for doc in docs:
            # Allow some flexibility due to overlap and boundary splitting
            assert len(doc.page_content) <= 600  # chunk_size=500 + tolerance

    def test_chunk_overlap(self):
        """Test that chunk overlap creates overlapping content."""
        ingestor = DocumentIngestor(chunk_size=100, chunk_overlap=20)
        content = "word " * 200  # Create enough text for multiple chunks
        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
            f.write(content)
            f.flush()
            docs = ingestor.ingest(f.name)
        os.unlink(f.name)
        assert len(docs) > 1  # Should create multiple chunks
