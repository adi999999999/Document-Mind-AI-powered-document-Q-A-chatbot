"""Document Mind - AI-powered document Q&A.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import logging
from pathlib import Path

import streamlit as st

from components import (
    chat_interface,
    comparison_panel,
    dashboard,
    history_panel,
    insights_panel,
    settings_panel,
    upload_component,
)
from config.settings import get_settings, setup_logging
from database.db import Database
from src.chat_manager import ChatManager
from src.embeddings import EmbeddingService
from src.rag_pipeline import RAGPipeline
from src.vector_store import VectorStore

STYLE_PATH = Path(__file__).parent / "styles" / "style.css"

PAGES = {
    "Home": ("🏠", dashboard.render),
    "Upload Documents": ("📄", upload_component.render),
    "AI Chat": ("💬", chat_interface.render),
    "Document Insights": ("🔍", insights_panel.render),
    "Document Comparison": ("⚖️", comparison_panel.render),
    "Chat History": ("🕘", history_panel.render),
    "Settings": ("⚙️", settings_panel.render),
}


@st.cache_resource(show_spinner=False)
def load_services() -> dict:
    """Create long-lived objects once per server process, not once per click."""
    base = get_settings()
    setup_logging(base.log_file)
    logging.getLogger(__name__).info("Starting Document Mind with %r", base)

    db = Database(base.db_path)
    embedder = EmbeddingService(base.embedding_model)
    pipeline = RAGPipeline(base, db, embedder, VectorStore(db))
    return {"base_settings": base, "db": db, "pipeline": pipeline, "chat": ChatManager(db)}


def inject_styles() -> None:
    css = STYLE_PATH.read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def main() -> None:
    st.set_page_config(page_title="Document Mind", page_icon="📚", layout="wide")
    inject_styles()

    services = load_services()
    ctx = {**services, "settings": settings_panel.effective_settings(services["base_settings"])}

    with st.sidebar:
        st.markdown(
            """<div class="dm-brand"><div class="dm-brand-logo">📚</div>
               <div><div class="dm-brand-name">Document Mind</div>
               <div class="dm-hint">Grounded AI for your documents</div></div></div>""",
            unsafe_allow_html=True,
        )
        st.session_state.setdefault("nav", "Home")
        page = st.radio(
            "Navigate",
            list(PAGES),
            key="nav",
            format_func=lambda name: f"{PAGES[name][0]}  {name}",
            label_visibility="collapsed",
        )
        st.divider()
        if ctx["settings"].gemini_api_key:
            st.success(f"LLM ready · {ctx['settings'].llm_model}", icon="✅")
        else:
            st.warning("No API key set. Add GEMINI_API_KEY to .env to enable answers.", icon="🔑")
        st.caption(f"Chunks: {ctx['settings'].chunk_size} · overlap {ctx['settings'].chunk_overlap} · top-k {ctx['settings'].top_k}")

    PAGES[page][1](ctx)


main()
