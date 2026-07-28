"""
multimodal_rag.py
-----------------
Multi-modal RAG pipeline: ingest PDFs, embed into ChromaDB, and query.

Key additions over the original notebook
-----------------------------------------
* load_existing_db()   – load a pre-built ChromaDB so no upload is required
* get_or_create_db()   – auto-select DB1 / DB2 (or an uploaded file) at startup
* query_rag()          – single entry-point used by the Streamlit front-end
"""

import json
import os
import tempfile
from typing import List, Optional

# ── Unstructured ────────────────────────────────────────────────────────────
from unstructured.partition.pdf import partition_pdf
from unstructured.chunking.title import chunk_by_title

# ── LangChain ───────────────────────────────────────────────────────────────
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.messages import HumanMessage

from dotenv import load_dotenv

load_dotenv()

# ── Constants ────────────────────────────────────────────────────────────────
DB1_PATH = "dbv1/chroma_db"   # pre-built DB for document 1
DB2_PATH = "dbv2/chroma_db"   # pre-built DB for document 2
EMBED_MODEL = "text-embedding-3-small"
ANSWER_MODEL = "gpt-4o-mini"
SUMMARY_MODEL = "gpt-4o-mini"


# ═══════════════════════════════════════════════════════════════════════════
# 1.  DOCUMENT PARTITIONING
# ═══════════════════════════════════════════════════════════════════════════

def partition_document(file_path: str):
    """Extract elements from PDF using unstructured (hi-res strategy)."""
    print(f"📄 Partitioning document: {file_path}")

    elements = partition_pdf(
        filename=file_path,
        strategy="hi_res",
        infer_table_structure=True,
        extract_image_block_types=["Image"],
        extract_image_block_to_payload=True,
    )

    print(f"✅ Extracted {len(elements)} elements")
    return elements


# ═══════════════════════════════════════════════════════════════════════════
# 2.  CHUNKING
# ═══════════════════════════════════════════════════════════════════════════

def create_chunks_by_title(elements):
    """Create title-based smart chunks from unstructured elements."""
    print("🔨 Creating smart chunks...")

    chunks = chunk_by_title(
        elements,
        max_characters=3000,
        new_after_n_chars=2400,
        combine_text_under_n_chars=500,
    )

    print(f"✅ Created {len(chunks)} chunks")
    return chunks


# ═══════════════════════════════════════════════════════════════════════════
# 3.  CONTENT SEPARATION & AI SUMMARISATION
# ═══════════════════════════════════════════════════════════════════════════

def separate_content_types(chunk) -> dict:
    """Pull text, tables, and images out of a single chunk."""
    content_data = {
        "text": chunk.text,
        "tables": [],
        "images": [],
        "types": ["text"],
    }

    if hasattr(chunk, "metadata") and hasattr(chunk.metadata, "orig_elements"):
        for element in chunk.metadata.orig_elements:
            element_type = type(element).__name__

            if element_type == "Table":
                content_data["types"].append("table")
                table_html = getattr(element.metadata, "text_as_html", element.text)
                content_data["tables"].append(table_html)

            elif element_type == "Image":
                if hasattr(element, "metadata") and hasattr(
                    element.metadata, "image_base64"
                ):
                    content_data["types"].append("image")
                    content_data["images"].append(element.metadata.image_base64)

    content_data["types"] = list(set(content_data["types"]))
    return content_data


def create_ai_enhanced_summary(
    text: str, tables: List[str], images: List[str]
) -> str:
    """Create an AI-enhanced, searchable description of mixed content."""
    try:
        llm = ChatOpenAI(model=SUMMARY_MODEL, temperature=0)

        prompt_text = f"""You are creating a searchable description for document content retrieval.

CONTENT TO ANALYZE:
TEXT CONTENT:
{text}

"""
        if tables:
            prompt_text += "TABLES:\n"
            for i, table in enumerate(tables):
                prompt_text += f"Table {i + 1}:\n{table}\n\n"

            prompt_text += """
YOUR TASK:
Generate a comprehensive, searchable description that covers:

1. Key facts, numbers, and data points from text and tables
2. Main topics and concepts discussed
3. Questions this content could answer
4. Visual content analysis (charts, diagrams, patterns in images)
5. Alternative search terms users might use

Make it detailed and searchable - prioritize findability over brevity.

SEARCHABLE DESCRIPTION:"""

        message_content = [{"type": "text", "text": prompt_text}]

        for image_base64 in images:
            message_content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{image_base64}"},
                }
            )

        message = HumanMessage(content=message_content)
        response = llm.invoke([message])
        return response.content

    except Exception as e:
        print(f"     ❌ AI summary failed: {e}")
        summary = f"{text[:300]}..."
        if tables:
            summary += f" [Contains {len(tables)} table(s)]"
        if images:
            summary += f" [Contains {len(images)} image(s)]"
        return summary


def summarise_chunks(chunks) -> List[Document]:
    """Process all chunks, generating AI summaries for mixed-content ones."""
    print("🧠 Processing chunks with AI Summaries...")

    langchain_documents = []
    total_chunks = len(chunks)

    for i, chunk in enumerate(chunks):
        print(f"   Processing chunk {i + 1}/{total_chunks}")
        content_data = separate_content_types(chunk)

        print(
            f"     Types found: {content_data['types']} | "
            f"Tables: {len(content_data['tables'])}, "
            f"Images: {len(content_data['images'])}"
        )

        if content_data["tables"] or content_data["images"]:
            print("     → Creating AI summary for mixed content...")
            try:
                enhanced_content = create_ai_enhanced_summary(
                    content_data["text"],
                    content_data["tables"],
                    content_data["images"],
                )
                print(f"     → AI summary: {enhanced_content[:200]}...")
            except Exception as e:
                print(f"     ❌ {e}")
                enhanced_content = content_data["text"]
        else:
            print("     → Using raw text (no tables/images)")
            enhanced_content = content_data["text"]

        # Page number
        page_number = None
        if hasattr(chunk, "metadata"):
            page_number = getattr(chunk.metadata, "page_number", None)
            if page_number is None and hasattr(chunk.metadata, "orig_elements"):
                for el in chunk.metadata.orig_elements:
                    if hasattr(el, "metadata") and hasattr(
                        el.metadata, "page_number"
                    ):
                        page_number = el.metadata.page_number
                        break

        # Source type tag
        has_table = bool(content_data["tables"])
        has_image = bool(content_data["images"])
        if has_table and has_image:
            source_type = "table+image"
        elif has_table:
            source_type = "table"
        elif has_image:
            source_type = "image"
        else:
            source_type = "text"

        doc = Document(
            page_content=enhanced_content,
            metadata={
                "original_content": json.dumps(
                    {
                        "raw_text": content_data["text"],
                        "tables_html": content_data["tables"],
                        "images_base64": content_data["images"],
                    }
                ),
                "source_type": source_type,
                "page_number": page_number,
                "chunk_index": i + 1,
            },
        )
        langchain_documents.append(doc)

    print(f"✅ Processed {len(langchain_documents)} chunks")
    return langchain_documents


# ═══════════════════════════════════════════════════════════════════════════
# 4.  VECTOR STORE HELPERS
# ═══════════════════════════════════════════════════════════════════════════

def _embedding_model():
    return OpenAIEmbeddings(model=EMBED_MODEL)


def create_vector_store(
    documents: List[Document], persist_directory: str = DB2_PATH
) -> Chroma:
    """Embed documents and persist a new ChromaDB vector store."""
    print("🔮 Creating embeddings and storing in ChromaDB...")

    vectorstore = Chroma.from_documents(
        documents=documents,
        embedding=_embedding_model(),
        persist_directory=persist_directory,
        collection_metadata={"hnsw:space": "cosine"},
    )

    print(f"✅ Vector store saved to {persist_directory}")
    return vectorstore


def load_existing_db(persist_directory: str) -> Optional[Chroma]:
    """
    Load a pre-built ChromaDB from disk without re-embedding anything.

    Returns None if the directory does not exist or appears empty.
    """
    if not os.path.isdir(persist_directory):
        print(f"⚠️  DB path not found: {persist_directory}")
        return None

    # A valid Chroma directory always contains chroma.sqlite3
    sqlite_path = os.path.join(persist_directory, "chroma.sqlite3")
    if not os.path.isfile(sqlite_path):
        print(f"⚠️  No chroma.sqlite3 found in {persist_directory}")
        return None

    print(f"📂 Loading existing DB from {persist_directory} ...")
    vectorstore = Chroma(
        persist_directory=persist_directory,
        embedding_function=_embedding_model(),
        collection_metadata={"hnsw:space": "cosine"},
    )
    count = vectorstore._collection.count()
    print(f"✅ Loaded DB with {count} embedded chunks")
    return vectorstore


def get_or_create_db(prefer: str = "db1") -> Optional[Chroma]:
    """
    Return a ready-to-query vector store.

    Priority:
      1. DB1 (dbv1/chroma_db) if prefer='db1' and it exists
      2. DB2 (dbv2/chroma_db) if prefer='db2' and it exists
      3. Fall back to whichever DB exists
      4. Return None if neither DB exists (caller must handle)
    """
    path_map = {"db1": DB1_PATH, "db2": DB2_PATH}
    primary = path_map.get(prefer, DB1_PATH)
    fallback = DB2_PATH if primary == DB1_PATH else DB1_PATH

    db = load_existing_db(primary)
    if db is not None:
        return db

    print(f"ℹ️  Trying fallback DB: {fallback}")
    db = load_existing_db(fallback)
    if db is not None:
        return db

    print("❌ No pre-built DB found. Please ingest a PDF first.")
    return None


# ═══════════════════════════════════════════════════════════════════════════
# 5.  FULL INGESTION PIPELINE
# ═══════════════════════════════════════════════════════════════════════════

def run_complete_ingestion_pipeline(
    pdf_path: str, persist_directory: str = DB2_PATH
) -> Chroma:
    """End-to-end ingestion: partition → chunk → summarise → embed → store."""
    print("🚀 Starting RAG Ingestion Pipeline")
    print("=" * 50)

    elements = partition_document(pdf_path)
    chunks = create_chunks_by_title(elements)
    summarised = summarise_chunks(chunks)
    db = create_vector_store(summarised, persist_directory=persist_directory)

    print("🎉 Pipeline completed successfully!")
    return db


def upload_and_add_to_db(
    file_bytes: bytes,
    filename: str,
    persist_directory: str = DB2_PATH,
) -> Chroma:
    """
    Accept a PDF as raw bytes (e.g. from Streamlit file_uploader),
    run the full pipeline, and ADD the new docs into the existing ChromaDB.
    Existing documents in the DB are preserved.
    """
    print(f"📤 Received upload: {filename}")

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name

    try:
        print("🚀 Running ingestion pipeline on uploaded file...")
        print("=" * 50)

        elements = partition_document(tmp_path)
        chunks = create_chunks_by_title(elements)
        summarised = summarise_chunks(chunks)

        print("🔮 Adding new documents to existing ChromaDB...")
        vectorstore = Chroma(
            persist_directory=persist_directory,
            embedding_function=_embedding_model(),
            collection_metadata={"hnsw:space": "cosine"},
        )
        vectorstore.add_documents(summarised)

        print(f"✅ Added {len(summarised)} new chunks from '{filename}' to DB")
        print("🎉 Upload pipeline completed successfully!")
        return vectorstore

    finally:
        os.unlink(tmp_path)


# ═══════════════════════════════════════════════════════════════════════════
# 6.  ANSWER GENERATION
# ═══════════════════════════════════════════════════════════════════════════

def generate_final_answer(chunks: List[Document], query: str) -> str:
    """Generate a multi-modal answer from retrieved chunks."""
    try:
        llm = ChatOpenAI(model=ANSWER_MODEL, temperature=0)

        prompt_text = (
            f"Based on the following documents, please answer this question: {query}\n\n"
            "CONTENT TO ANALYZE:\n"
        )

        for i, chunk in enumerate(chunks):
            prompt_text += f"--- Document {i + 1} ---\n"

            if "original_content" in chunk.metadata:
                original_data = json.loads(chunk.metadata["original_content"])

                raw_text = original_data.get("raw_text", "")
                if raw_text:
                    prompt_text += f"TEXT:\n{raw_text}\n\n"

                tables_html = original_data.get("tables_html", [])
                if tables_html:
                    prompt_text += "TABLES:\n"
                    for j, table in enumerate(tables_html):
                        prompt_text += f"Table {j + 1}:\n{table}\n\n"

            prompt_text += "\n"

        prompt_text += (
            "\nPlease provide a clear, comprehensive answer using the text, tables, "
            "and images above. If the documents don't contain sufficient information "
            'to answer the question, say "I don\'t have enough information to answer '
            'that question based on the provided documents."\n\nANSWER:'
        )

        message_content = [{"type": "text", "text": prompt_text}]

        # Attach images from all retrieved chunks
        for chunk in chunks:
            if "original_content" in chunk.metadata:
                original_data = json.loads(chunk.metadata["original_content"])
                for image_base64 in original_data.get("images_base64", []):
                    message_content.append(
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{image_base64}"
                            },
                        }
                    )

        message = HumanMessage(content=message_content)
        response = llm.invoke([message])
        return response.content

    except Exception as e:
        print(f"❌ Answer generation failed: {e}")
        return "Sorry, I encountered an error while generating the answer."


# ═══════════════════════════════════════════════════════════════════════════
# 7.  UNIFIED QUERY ENTRY-POINT  (used by Streamlit)
# ═══════════════════════════════════════════════════════════════════════════

def query_rag(
    query: str,
    db: Chroma,
    k: int = 3,
) -> dict:
    """
    Query an existing vector store and return both the answer and source chunks.

    Returns
    -------
    {
        "answer": str,
        "source_chunks": List[Document]
    }
    """
    retriever = db.as_retriever(search_kwargs={"k": k})
    retrieved_chunks = retriever.invoke(query)
    answer = generate_final_answer(retrieved_chunks, query)

    return {
        "answer": answer,
        "source_chunks": retrieved_chunks,
    }


# ═══════════════════════════════════════════════════════════════════════════
# 8.  MISC UTILITIES
# ═══════════════════════════════════════════════════════════════════════════

def export_chunks_to_json(
    chunks: List[Document], filename: str = "chunks_export.json"
) -> list:
    """Export processed chunks to a clean JSON file."""
    export_data = []
    for i, doc in enumerate(chunks):
        chunk_data = {
            "chunk_id": i + 1,
            "enhanced_content": doc.page_content,
            "metadata": {
                "original_content": json.loads(
                    doc.metadata.get("original_content", "{}")
                )
            },
        }
        export_data.append(chunk_data)

    with open(filename, "w", encoding="utf-8") as f:
        json.dump(export_data, f, indent=2, ensure_ascii=False)

    print(f"✅ Exported {len(export_data)} chunks to {filename}")
    return export_data
