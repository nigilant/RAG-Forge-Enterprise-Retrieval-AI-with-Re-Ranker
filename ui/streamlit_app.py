"""Streamlit chat UI for RAG Forge: Enterprise Retrieval AI with Re-Ranker.

Provides an interactive web interface for uploading multi-format documents,
configuring two-stage retrieval settings, querying knowledge base with Google Gemini,
and visualizing source attribution and pipeline latency metrics.
"""

import os
from pathlib import Path
import sys
from typing import Any

# Ensure project root is in sys.path for direct module resolution
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import streamlit as st

from app.config import get_settings
from app.core.rag_pipeline import RAGPipeline, get_pipeline
from app.utils.logger import get_logger

logger = get_logger(__name__)

# -----------------------------------------------------------------------------
# Page Configuration
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="RAG Forge",
    page_icon="🔥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -----------------------------------------------------------------------------
# Cached Pipeline Singleton
# -----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Initializing RAG Forge pipeline and models...")
def load_pipeline() -> RAGPipeline:
    """Load and cache the RAGPipeline instance.

    Returns:
        RAGPipeline: Singleton RAG pipeline instance.
    """
    logger.info("Initializing cached RAGPipeline in Streamlit UI...")
    return get_pipeline()


# -----------------------------------------------------------------------------
# Session State Initialization
# -----------------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

if "use_reranker" not in st.session_state:
    st.session_state.use_reranker = True

if "top_k_retrieval" not in st.session_state:
    st.session_state.top_k_retrieval = 20

if "top_k_rerank" not in st.session_state:
    st.session_state.top_k_rerank = 5

if "ingested_file_names" not in st.session_state:
    st.session_state.ingested_file_names = set()

# Initialize pipeline
try:
    pipeline = load_pipeline()
    settings = get_settings()
except Exception as err:
    st.error(f"Fatal initialization error: {err}")
    st.stop()

# Ensure uploads directory exists
UPLOAD_DIR = Path("data/uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


# -----------------------------------------------------------------------------
# Helper Functions
# -----------------------------------------------------------------------------
def render_sources(sources: list[dict[str, Any]]) -> None:
    """Render retrieved and re-ranked context sources in an expander table.

    Args:
        sources: List of source dictionaries matching SourceInfo schema.
    """
    if not sources:
        return

    with st.expander(f"📎 Sources ({len(sources)})", expanded=False):
        table_rows: list[dict[str, Any]] = []
        for s in sources:
            file_name = s.get("file_name", "Unknown")
            page = s.get("page_number")
            page_str = str(page) if page is not None else "N/A"
            score = float(s.get("relevance_score", 0.0))
            preview = str(s.get("content_preview", ""))

            table_rows.append(
                {
                    "Source File": file_name,
                    "Page": page_str,
                    "Relevance Score": f"{score:.4f}",
                    "Content Preview": preview,
                }
            )

        df = pd.DataFrame(table_rows)
        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Source File": st.column_config.TextColumn("Source File", width="medium"),
                "Page": st.column_config.TextColumn("Page", width="small"),
                "Relevance Score": st.column_config.TextColumn("Relevance Score", width="small"),
                "Content Preview": st.column_config.TextColumn("Content Preview", width="large"),
            },
        )


def render_metrics(metrics: dict[str, Any]) -> None:
    """Render pipeline latency and re-ranking metrics in an expander.

    Args:
        metrics: Dictionary containing retrieval, re-rank, generation, and total times.
    """
    if not metrics:
        return

    with st.expander("⏱️ Pipeline Metrics", expanded=False):
        col1, col2, col3, col4 = st.columns(4)
        col1.metric(
            label="Vector Retrieval",
            value=f"{metrics.get('retrieval_time_ms', 0.0):.1f} ms",
        )
        col2.metric(
            label="Re-Ranking",
            value=f"{metrics.get('rerank_time_ms', 0.0):.1f} ms",
        )
        col3.metric(
            label="LLM Generation",
            value=f"{metrics.get('generation_time_ms', 0.0):.1f} ms",
        )
        col4.metric(
            label="Total Time",
            value=f"{metrics.get('total_time_ms', 0.0):.1f} ms",
        )

        reranker_used = metrics.get("reranker_used", False)
        status_text = (
            "🟢 **Enabled** (MS-MARCO Cross-Encoder applied)"
            if reranker_used
            else "⚪ **Disabled** (Top-K vector results passed directly)"
        )
        st.markdown(f"**Re-Ranker Stage:** {status_text}")


# -----------------------------------------------------------------------------
# Sidebar
# -----------------------------------------------------------------------------
with st.sidebar:
    st.title("🔥 RAG Forge")
    st.caption("Enterprise Retrieval AI with Cross-Encoder Re-Ranking")
    st.markdown("---")

    # 1. Document Upload Section
    st.subheader("📤 Document Upload")
    uploaded_files = st.file_uploader(
        "Upload knowledge base files",
        type=["pdf", "docx", "txt", "md", "html", "csv"],
        accept_multiple_files=True,
        help="Supported formats: PDF, DOCX, TXT, MD, HTML, CSV",
    )

    if uploaded_files:
        if st.button("🚀 Ingest Uploaded Documents", type="primary", use_container_width=True):
            with st.spinner("Ingesting and indexing documents..."):
                ingest_count = 0
                for uploaded_file in uploaded_files:
                    target_path = UPLOAD_DIR / uploaded_file.name
                    with open(target_path, "wb") as f:
                        f.write(uploaded_file.getbuffer())

                    try:
                        res = pipeline.ingest_document(str(target_path))
                        num_chunks = res.get("num_chunks", 0)
                        st.session_state.ingested_file_names.add(uploaded_file.name)
                        st.success(f"✅ **{uploaded_file.name}**: {num_chunks} chunks ingested")
                        ingest_count += 1
                    except Exception as e:
                        st.error(f"❌ Failed to ingest **{uploaded_file.name}**: {e}")
                        logger.error(f"Ingestion error for {uploaded_file.name}: {e}", exc_info=True)

                if ingest_count > 0:
                    st.rerun()

    st.markdown("---")

    # 2. Ingested Documents Section
    st.subheader("📚 Ingested Documents")
    try:
        docs = pipeline.list_documents()
    except Exception as e:
        logger.error(f"Failed to list documents: {e}", exc_info=True)
        docs = []

    if docs:
        doc_rows: list[dict[str, Any]] = []
        for d in docs:
            doc_rows.append(
                {
                    "File Name": d.get("file_name", "Unknown"),
                    "Type": str(d.get("file_type", "")).upper(),
                    "Chunks": d.get("num_chunks", 0),
                }
            )

        st.dataframe(
            pd.DataFrame(doc_rows),
            use_container_width=True,
            hide_index=True,
        )
        st.caption(f"Total documents: {len(docs)}")

        if st.button("🗑️ Clear All Documents", type="secondary", use_container_width=True):
            try:
                with st.spinner("Clearing vector database..."):
                    pipeline.clear_all()
                    st.session_state.ingested_file_names.clear()
                st.success("All documents and embeddings successfully removed.")
                st.rerun()
            except Exception as e:
                st.error(f"Failed to clear documents: {e}")
                logger.error(f"Clear all error: {e}", exc_info=True)
    else:
        st.info("No documents currently ingested. Upload documents above to begin.")

    st.markdown("---")

    # 3. Settings Section (Expander)
    with st.expander("⚙️ Settings", expanded=False):
        use_reranker = st.toggle(
            "Use Re-Ranker",
            value=st.session_state.use_reranker,
            help="Enable cross-encoder scoring stage to refine document order and precision.",
        )
        st.session_state.use_reranker = use_reranker

        top_k_retrieval = st.slider(
            "Top-K Retrieval",
            min_value=1,
            max_value=50,
            value=st.session_state.top_k_retrieval,
            help="Number of candidates retrieved from vector store in stage 1.",
        )
        st.session_state.top_k_retrieval = top_k_retrieval

        top_k_rerank = st.slider(
            "Top-K After Re-Rank",
            min_value=1,
            max_value=20,
            value=st.session_state.top_k_rerank,
            help="Number of top candidates kept after re-ranking stage.",
        )
        st.session_state.top_k_rerank = top_k_rerank

        st.markdown("---")
        if st.button("🧹 Clear Chat History", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    # System Status Indicator
    if not settings.GOOGLE_API_KEY and not os.environ.get("GOOGLE_API_KEY"):
        st.warning("⚠️ **GOOGLE_API_KEY** not detected in configuration. Please check your `.env` file.")


# -----------------------------------------------------------------------------
# Main Chat Area
# -----------------------------------------------------------------------------
st.title("🔥 RAG Forge: Enterprise Retrieval AI")
st.subheader("Intelligent document Q&A with Re-Ranking")

# Display helpful prompt if knowledge base is empty
try:
    active_docs = pipeline.list_documents()
except Exception:
    active_docs = []

if not active_docs and not st.session_state.messages:
    st.info(
        "👋 **Welcome to RAG Forge!**\n\n"
        "To get started:\n"
        "1. Upload one or more documents (.pdf, .docx, .txt, .md, .html, .csv) in the sidebar.\n"
        "2. Click **🚀 Ingest Uploaded Documents** to generate vector embeddings.\n"
        "3. Ask any questions about your documents in the chat box below!"
    )

# Display chat message history
for message in st.session_state.messages:
    role = message.get("role", "user")
    content = message.get("content", "")

    with st.chat_message(role):
        st.markdown(content)
        if role == "assistant":
            if message.get("sources"):
                render_sources(message["sources"])
            if message.get("metrics"):
                render_metrics(message["metrics"])

# Chat Input & Query Processing
if prompt := st.chat_input("Ask a question about your documents..."):
    # Check if vector store has any documents ingested
    try:
        available_docs = pipeline.list_documents()
    except Exception:
        available_docs = []

    if not available_docs:
        st.warning("⚠️ Please upload and ingest documents first")
    else:
        # Display and record user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Generate and display assistant response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    result = pipeline.query(
                        question=prompt,
                        use_reranker=st.session_state.use_reranker,
                        top_k_retrieval=st.session_state.top_k_retrieval,
                        top_k_rerank=st.session_state.top_k_rerank,
                    )

                    answer = result.get("answer", "No answer could be generated.")
                    sources = result.get("sources", [])
                    metrics = {
                        "retrieval_time_ms": result.get("retrieval_time_ms", 0.0),
                        "rerank_time_ms": result.get("rerank_time_ms", 0.0),
                        "generation_time_ms": result.get("generation_time_ms", 0.0),
                        "total_time_ms": result.get("total_time_ms", 0.0),
                        "reranker_used": result.get(
                            "reranker_used", st.session_state.use_reranker
                        ),
                    }

                    st.markdown(answer)
                    render_sources(sources)
                    render_metrics(metrics)

                    # Save assistant message to session state
                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": answer,
                            "sources": sources,
                            "metrics": metrics,
                        }
                    )

                except Exception as e:
                    logger.error(f"Error querying RAG pipeline: {e}", exc_info=True)
                    st.error(f"Query execution failed: {str(e)}")
