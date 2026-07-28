"""
app.py  –  Streamlit front-end for the Multi-Modal RAG pipeline
---------------------------------------------------------------
Run with:
    streamlit run app.py
"""

import streamlit as st
import json
import os

# ── Page config (must be the very first Streamlit call) ──────────────────
st.set_page_config(
    page_title="Multi-Modal RAG",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Inject external CSS ──────────────────────────────────────────────────
def _load_css(path: str):
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

_load_css("styles/main.css")
_load_css("styles/sidebar.css")
_load_css("styles/chat.css")

# ── RAG imports ───────────────────────────────────────────────────────────
from multimodal_rag import (
    get_or_create_db,
    upload_and_add_to_db,
    query_rag,
    DB1_PATH,
    DB2_PATH,
)

# ═════════════════════════════════════════════════════════════════════════
# SESSION STATE
# ═════════════════════════════════════════════════════════════════════════
if "db" not in st.session_state:
    st.session_state.db = None
if "messages" not in st.session_state:
    st.session_state.messages = []
if "db_source" not in st.session_state:
    st.session_state.db_source = None
if "processing" not in st.session_state:
    st.session_state.processing = False


# ═════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ═════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown('<div class="sidebar-header">', unsafe_allow_html=True)
    st.markdown("## 🧠 Knowledge Base")
    st.markdown("</div>", unsafe_allow_html=True)

    # ── Pre-built DB selector ──────────────────────────────────────────
    st.markdown("### 📚 Use Pre-built Database")

    db1_exists = os.path.isfile(os.path.join(DB1_PATH, "chroma.sqlite3"))
    db2_exists = os.path.isfile(os.path.join(DB2_PATH, "chroma.sqlite3"))

    db_options = {}
    if db1_exists:
        db_options["DB1 – Document 1"] = "db1"
    if db2_exists:
        db_options["DB2 – Document 2"] = "db2"

    if db_options:
        selected_label = st.selectbox(
            "Select knowledge base",
            options=list(db_options.keys()),
            help="These databases were pre-built from embedded PDFs.",
        )
        if st.button("🔌 Load Selected DB", use_container_width=True):
            with st.spinner("Loading database…"):
                prefer = db_options[selected_label]
                db = get_or_create_db(prefer=prefer)
                if db is not None:
                    st.session_state.db = db
                    st.session_state.db_source = selected_label
                    st.session_state.messages = []
                    st.success(f"✅ Loaded {selected_label}")
                else:
                    st.error("Could not load the selected database.")
    else:
        st.info("No pre-built databases found.\nIngest a PDF below to get started.")

    st.divider()

    # ── Dynamic upload ─────────────────────────────────────────────────
    st.markdown("### 📤 Upload a New PDF")

    uploaded_file = st.file_uploader(
        "Upload PDF",
        type=["pdf"],
        label_visibility="collapsed",
    )

    target_db = st.radio(
        "Add to database",
        options=["DB1 (dbv1/chroma_db)", "DB2 (dbv2/chroma_db)"],
        horizontal=True,
    )
    persist_dir = DB1_PATH if "DB1" in target_db else DB2_PATH

    if uploaded_file and st.button("⚙️ Ingest & Add to DB", use_container_width=True):
        with st.spinner(f"Processing '{uploaded_file.name}'… this may take a while."):
            try:
                db = upload_and_add_to_db(
                    file_bytes=uploaded_file.read(),
                    filename=uploaded_file.name,
                    persist_directory=persist_dir,
                )
                st.session_state.db = db
                st.session_state.db_source = f"Uploaded: {uploaded_file.name}"
                st.session_state.messages = []
                st.success(f"✅ '{uploaded_file.name}' ingested and added to {target_db}!")
            except Exception as e:
                st.error(f"Ingestion failed: {e}")

    st.divider()

    # ── Status indicator ───────────────────────────────────────────────
    if st.session_state.db is not None:
        count = st.session_state.db._collection.count()
        st.markdown(
            f'<div class="db-status active">'
            f"🟢 <strong>Active DB</strong><br/>"
            f"<small>{st.session_state.db_source}</small><br/>"
            f"<small>{count} chunks indexed</small>"
            f"</div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="db-status inactive">'
            "🔴 <strong>No database loaded</strong><br/>"
            "<small>Load a DB or upload a PDF to begin.</small>"
            "</div>",
            unsafe_allow_html=True,
        )

    st.divider()

    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


# ═════════════════════════════════════════════════════════════════════════
# MAIN AREA
# ═════════════════════════════════════════════════════════════════════════
st.markdown('<div class="main-header">', unsafe_allow_html=True)
st.markdown("# 🔍 Multi-Modal RAG Assistant")
st.markdown(
    "Ask questions about your documents. The assistant understands **text, tables, and images**."
)
st.markdown("</div>", unsafe_allow_html=True)

# ── Guard: no DB loaded ────────────────────────────────────────────────
if st.session_state.db is None:
    st.markdown(
        '<div class="empty-state">'
        "<h3>👈 Get started from the sidebar</h3>"
        "<p>Load a pre-built database or upload a PDF to begin chatting.</p>"
        "</div>",
        unsafe_allow_html=True,
    )
    st.stop()

# ── Chat history ───────────────────────────────────────────────────────
chat_container = st.container()

with chat_container:
    for msg in st.session_state.messages:
        role = msg["role"]
        with st.chat_message(role):
            st.markdown(msg["content"])

            # Show source metadata expander for assistant messages
            if role == "assistant" and msg.get("sources"):
                with st.expander("📎 View source chunks", expanded=False):
                    for i, src in enumerate(msg["sources"]):
                        st.markdown(f"**Chunk {i + 1}**")
                        meta = src.get("metadata", {})
                        cols = st.columns(3)
                        cols[0].markdown(f"*Page:* `{meta.get('page_number', 'N/A')}`")
                        cols[1].markdown(f"*Type:* `{meta.get('source_type', 'N/A')}`")
                        cols[2].markdown(f"*Index:* `{meta.get('chunk_index', 'N/A')}`")
                        st.caption(src.get("preview", ""))
                        st.divider()

# ── Input ──────────────────────────────────────────────────────────────
query = st.chat_input("Ask a question about your documents…")

if query:
    # Add user message
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    # Generate answer
    with st.chat_message("assistant"):
        with st.spinner("Searching knowledge base…"):
            try:
                result = query_rag(query=query, db=st.session_state.db, k=3)
                answer = result["answer"]
                source_chunks = result["source_chunks"]

                st.markdown(answer)

                # Build lightweight source summaries for session state
                sources_summary = []
                for chunk in source_chunks:
                    try:
                        orig = json.loads(
                            chunk.metadata.get("original_content", "{}")
                        )
                        preview = orig.get("raw_text", chunk.page_content)[:250] + "…"
                    except Exception:
                        preview = chunk.page_content[:250] + "…"

                    sources_summary.append(
                        {
                            "metadata": {
                                "page_number": chunk.metadata.get("page_number"),
                                "source_type": chunk.metadata.get("source_type"),
                                "chunk_index": chunk.metadata.get("chunk_index"),
                            },
                            "preview": preview,
                        }
                    )

                # Show sources inline
                with st.expander("📎 View source chunks", expanded=False):
                    for i, src in enumerate(sources_summary):
                        st.markdown(f"**Chunk {i + 1}**")
                        meta = src["metadata"]
                        cols = st.columns(3)
                        cols[0].markdown(f"*Page:* `{meta.get('page_number', 'N/A')}`")
                        cols[1].markdown(f"*Type:* `{meta.get('source_type', 'N/A')}`")
                        cols[2].markdown(f"*Index:* `{meta.get('chunk_index', 'N/A')}`")
                        st.caption(src["preview"])
                        st.divider()

            except Exception as e:
                answer = f"❌ Error: {e}"
                sources_summary = []
                st.error(answer)

    # Persist to session state
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer,
            "sources": sources_summary,
        }
    )
