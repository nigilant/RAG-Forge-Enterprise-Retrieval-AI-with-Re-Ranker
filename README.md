# 🔥 RAG Forge: Enterprise Retrieval AI with Re-Ranker

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-green.svg)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.30+-red.svg)](https://streamlit.io/)
[![ChromaDB](https://img.shields.io/badge/Vector%20Store-ChromaDB-purple.svg)](https://www.trychroma.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**RAG Forge** is a production-grade Enterprise Retrieval-Augmented Generation (RAG) system engineered for high-precision question answering and enterprise search. By incorporating a state-of-the-art **two-stage retrieval pipeline** (Bi-Encoder Dense Retrieval + Cross-Encoder Re-Ranking) paired with **Google Gemini LLM**, RAG Forge significantly mitigates hallucinations and delivers verified, citation-backed answers from enterprise document corpora.

---

## 🏛️ Architecture Overview

RAG Forge implements a two-stage retrieval architecture designed for enterprise precision:

```
DOCUMENT INGESTION PIPELINE:
[ Documents: PDF, DOCX, TXT, MD, HTML, CSV ]
                    │
                    ▼
          [ Document Parser ]
                    │
                    ▼
     [ Recursive Text Chunking ] (chunk_size=1000, overlap=200)
                    │
                    ▼
 [ Sentence-Transformers Embedding ] (all-MiniLM-L6-v2)
                    │
                    ▼
         [ ChromaDB Vector Store ] (Persistent Storage)


QUERY & RETRIEVAL PIPELINE:
               [ User Query ]
                    │
                    ▼
      Stage 1: Vector Search (ChromaDB) ──► Retrieves Top-20 Chunks (High Recall)
                    │
                    ▼
      Stage 2: Cross-Encoder Re-Ranker  ──► Re-Scores & Re-Ranks to Top-5 Chunks (High Precision)
               (ms-marco-MiniLM-L-6-v2)
                    │
                    ▼
      Stage 3: Context Augmentation     ──► Prompt with Grounded Sources
                    │
                    ▼
      Stage 4: Google Gemini LLM        ──► Generates Accurate Answer + Citations
               (gemini-2.0-flash)
                    │
                    ▼
        [ Answer + Verified Sources + Execution Metrics ]
```

---

## ✨ Features

- 📄 **Multi-Format Ingestion**: Native parsing support for **PDF** (`.pdf`), **Word** (`.docx`), **Plain Text** (`.txt`), **Markdown** (`.md`), **HTML** (`.html`, `.htm`), and **CSV** (`.csv`).
- 🔍 **Dense Semantic Search**: Fast, vector-indexed semantic retrieval using `sentence-transformers` (`all-MiniLM-L6-v2`) and **ChromaDB**.
- 🎯 **Cross-Encoder Re-Ranking**: Deep interaction scoring with `cross-encoder/ms-marco-MiniLM-L-6-v2` to filter out irrelevant chunks and rank the most salient context to the top.
- ⚡ **Google Gemini Integration**: Fast, grounded response synthesis powered by Google Gemini (`gemini-3.6-flash` / `gemini-1.5-pro`).
- 📌 **Exact Source Attribution**: Every response includes file names, page numbers/chunk indices, relevance confidence scores, and preview excerpts.
- ⏱️ **Stage-by-Stage Latency Metrics**: Detailed execution breakdown tracking retrieval time, re-ranking time, generation time, and total latency.
- ⚖️ **Side-by-Side Comparison Mode**: Benchmark vector retrieval alone vs. vector retrieval with re-ranking to evaluate precision and score distribution.
- 💻 **Interactive Streamlit UI**: User-friendly dashboard for uploading documents, running interactive queries, comparing search modes, and managing the vector collection.
- 🚀 **Production REST API**: Fully typed, asynchronous FastAPI backend with automated OpenAPI/Swagger documentation.

---

## 🛠️ Tech Stack

| Component | Technology | Description |
|---|---|---|
| **Language** | Python 3.11+ | Modern, strongly typed backend |
| **API Framework** | FastAPI | High-performance async REST API |
| **Web UI** | Streamlit | Interactive user interface and analytics dashboard |
| **Vector Store** | ChromaDB | Lightweight, persistent embedded vector database |
| **Dense Embeddings** | Sentence-Transformers | `all-MiniLM-L6-v2` for fast semantic vector indexing |
| **Re-Ranker** | Cross-Encoder | `cross-encoder/ms-marco-MiniLM-L-6-v2` for joint-attention re-scoring |
| **LLM** | Google Gemini | `gemini-2.0-flash` via `google-generativeai` |
| **Document Parsers** | PyMuPDF, python-docx, BeautifulSoup4 | Robust extraction across document types |
| **Configuration** | Pydantic Settings | Type-safe environment variable management |
| **Testing** | Pytest | Comprehensive unit and integration test suite |

---

## 🚀 Quick Start

### 1. Clone the Repository
```bash
git clone https://github.com/your-username/rag-forge.git
cd "RAG Forge Enterprise Retrieval AI with Re-Ranker"
```

### 2. Create and Activate Virtual Environment
**On Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**On Linux / macOS:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables
Copy the `.env.example` file to `.env` and add your Google Gemini API key:
```bash
copy .env.example .env   # Windows
# or: cp .env.example .env # Linux/macOS
```

Edit `.env`:
```ini
GOOGLE_API_KEY=your_gemini_api_key_here
EMBEDDING_MODEL=all-MiniLM-L6-v2
RE_RANKER_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2
LLM_MODEL=gemini-2.0-flash
LLM_TEMPERATURE=0.3
CHUNK_SIZE=1000
CHUNK_OVERLAP=200
TOP_K_RETRIEVAL=20
TOP_K_RERANK=5
CHROMA_PERSIST_DIR=data/chroma_db
API_HOST=0.0.0.0
API_PORT=8000
```

### 5. Start the FastAPI Backend
```bash
python -m app.main
# or: uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

### 6. Start the Streamlit UI
In a new terminal (with the virtual environment activated):
```bash
streamlit run ui/streamlit_app.py
```

### 7. Access the Application
- 🌐 **Web UI**: [http://localhost:8501](http://localhost:8501)
- 📚 **Swagger API Docs**: [http://localhost:8000/docs](http://localhost:8000/docs)
- 📖 **ReDoc API Docs**: [http://localhost:8000/redoc](http://localhost:8000/redoc)

---

## 🔌 API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/health` | System health check and model configuration status |
| `POST` | `/api/ingest/upload` | Upload and index documents (PDF, DOCX, TXT, MD, HTML, CSV) |
| `GET` | `/api/ingest/documents` | List all indexed documents with chunk statistics |
| `DELETE` | `/api/ingest/documents/{file_name}` | Delete a specific document and its chunks from vector store |
| `DELETE` | `/api/ingest/clear` | Purge all indexed documents and vector embeddings |
| `POST` | `/api/query` | Execute RAG search with optional re-ranking and LLM answer generation |
| `POST` | `/api/query/compare` | Execute side-by-side comparison query (with vs. without re-ranker) |

---

## 🔬 How Re-Ranking Works

Standard vector retrieval (Bi-Encoder) computes embeddings for the query and documents independently, then calculates cosine similarity. While fast, it often yields false positives because it misses complex token interactions and question context.

**Cross-Encoder Re-Ranking** processes the query and candidate chunk *together* through cross-attention layers, computing a direct relevance score $P(\text{Relevant} \mid \text{Query}, \text{Chunk})$.

```
Standard Bi-Encoder:
Query ────► [Encoder] ──► Vector Q ──┐
                                     ├──► Cosine Similarity (Fast, approximate)
Doc   ────► [Encoder] ──► Vector D ──┘

Cross-Encoder (Re-Ranker):
[Query + Doc Chunk] ────► [Full Cross-Attention Transformer] ────► Calibrated Relevance Score (High precision)
```

### Example Comparison:

**Query**: *"What is the enterprise refund policy window?"*

- **Without Re-Ranker (Bi-Encoder alone)**:
  1. 📄 *Pricing.txt*: "Our pricing plans start at $99/mo for enterprise..." (Score: 0.74 - False Positive)
  2. 📄 *Sales.txt*: "Contact our sales team for enterprise solutions..." (Score: 0.71)
  3. 📄 *Policy.txt*: "Enterprise customers get a 60-day return window." (Score: 0.69)
- **With Cross-Encoder Re-Ranker**:
  1. 📄 *Policy.txt*: "Enterprise customers get a 60-day return window." (Score: +8.42 - **Promoted to Top 1**)
  2. 📄 *Policy.txt*: "Consumer refund policy is 14 days from purchase." (Score: +3.10)
  3. 📄 *Pricing.txt*: "Our pricing plans start at $99/mo for enterprise..." (Score: -2.15 - **Demoted**)

---

## 📁 Project Structure

```
RAG Forge Enterprise Retrieval AI with Re-Ranker/
├── app/
│   ├── __init__.py
│   ├── config.py                 # Pydantic environment configuration
│   ├── main.py                   # FastAPI application initialization
│   ├── api/
│   │   ├── __init__.py
│   │   ├── routes_health.py      # Health check endpoint
│   │   ├── routes_ingest.py      # Upload, listing, and deletion endpoints
│   │   └── routes_query.py       # Query and comparison endpoints
│   ├── core/
│   │   ├── __init__.py
│   │   ├── embeddings.py         # Sentence-Transformers embedding wrapper
│   │   ├── generator.py          # Google Gemini LLM answer generator
│   │   ├── ingestion.py          # Multi-format document loader and chunker
│   │   ├── rag_pipeline.py       # Orchestration pipeline
│   │   ├── reranker.py           # Cross-Encoder re-ranker implementation
│   │   └── vector_store.py       # ChromaDB vector store client
│   ├── models/
│   │   ├── __init__.py
│   │   └── schemas.py            # Pydantic request and response schemas
│   └── utils/
│       ├── __init__.py
│       └── logger.py             # Structured application logger
├── data/
│   ├── chroma_db/                # Persistent vector database files
│   └── uploads/                  # Temporary file upload staging
├── tests/
│   ├── __init__.py
│   ├── test_ingestion.py         # Unit tests for document ingestion
│   ├── test_retriever.py         # Unit tests for ChromaDB retrieval
│   ├── test_reranker.py          # Unit tests for Cross-Encoder re-ranking
│   └── test_pipeline.py          # End-to-end integration tests
├── ui/
│   ├── __init__.py
│   └── streamlit_app.py          # Interactive Streamlit application
├── .env.example                  # Environment configuration template
├── .gitignore                    # Git ignore patterns
├── README.md                     # Project documentation
└── requirements.txt              # Project dependencies
```

---

## ⚙️ Configuration Reference

| Setting | Type | Default | Description |
|---|---|---|---|
| `GOOGLE_API_KEY` | `string` | `""` | Google Gemini API Key for generation |
| `EMBEDDING_MODEL` | `string` | `all-MiniLM-L6-v2` | Hugging Face embedding model |
| `RE_RANKER_MODEL` | `string` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Hugging Face cross-encoder model |
| `LLM_MODEL` | `string` | `gemini-2.0-flash` | Gemini model name |
| `LLM_TEMPERATURE` | `float` | `0.3` | LLM generation sampling temperature |
| `CHUNK_SIZE` | `integer` | `1000` | Target characters per chunk |
| `CHUNK_OVERLAP` | `integer` | `200` | Overlap characters between chunks |
| `TOP_K_RETRIEVAL` | `integer` | `20` | Initial vector search candidate count |
| `TOP_K_RERANK` | `integer` | `5` | Top candidates retained after re-ranking |
| `CHROMA_PERSIST_DIR` | `string` | `data/chroma_db` | Storage path for ChromaDB vectors |
| `API_HOST` | `string` | `0.0.0.0` | FastAPI host bind address |
| `API_PORT` | `integer` | `8000` | FastAPI port |

---

## 🧪 Running Tests

Execute the automated test suite using `pytest`:

```bash
# Run all unit tests
pytest tests/ -v

# Run specific test modules
pytest tests/test_ingestion.py -v
pytest tests/test_retriever.py -v
pytest tests/test_reranker.py -v

# Run integration tests (requires GOOGLE_API_KEY)
pytest tests/test_pipeline.py -v
```

---

## 📄 License

Distributed under the MIT License. See `LICENSE` for more details.
