# 🧠 Multimodal RAG Document Intelligence

An AI-powered **Retrieval-Augmented Generation (RAG)** application that enables users to chat with PDF documents containing **text, tables, and images**. The system intelligently parses unstructured documents, stores semantic embeddings in a vector database, and generates context-aware responses with **source attribution** using Large Language Models.

> Transform static documents into an intelligent, searchable knowledge base powered by AI.

---

## ✨ Features

- 📄 Upload one or multiple PDF documents
- 📝 Extract text, tables, and images from complex PDFs
- ✂️ Intelligent document chunking with metadata preservation
- 🔍 Hybrid retrieval using **BM25 keyword search** and **semantic vector search**
- 🧠 Retrieval-Augmented Generation (RAG)
- 💬 Context-aware conversational question answering
- 📌 Source attribution with document name and page number
- 📚 Interactive chat interface
- 🖼️ Multimodal document understanding
- ⚡ Fast semantic retrieval using ChromaDB

---

## 🏗️ System Architecture

```text
                +---------------------+
                |   Upload PDF(s)     |
                +----------+----------+
                           |
                           v
          +-------------------------------+
          | Unstructured.io Parser        |
          | Extract Text, Tables, Images  |
          +---------------+---------------+
                          |
                          v
                +-------------------+
                | Smart Chunking    |
                +-------------------+
                          |
                          v
          +-------------------------------+
          | OpenAI Embeddings             |
          +-------------------------------+
                          |
                          v
                +-------------------+
                | ChromaDB          |
                | Vector Database   |
                +-------------------+
                          |
                    User Question
                          |
                          v
                +-------------------+
                | Hybrid Retrieval  |
                | BM25 + Vector     |
                +-------------------+
                          |
                          v
                +-------------------+
                | GPT-4o Mini       |
                +-------------------+
                          |
                          v
        AI Response + Source Attribution
```

---

# 📸 Screenshots

### Knowledge Base Selection

<p align="center">
  <img src="screenshots/knowledge-base.png" width="320">
</p>

---

### Upload PDF

<p align="center">
  <img src="screenshots/upload.png" width="650">
</p>

---

### AI Response

<p align="center">
  <img src="screenshots/response.png" width="700">
</p>

---

### Source Attribution

<p align="center">
  <img src="screenshots/source-attribution.png" width="700">
</p>

---

## 🛠️ Tech Stack

| Category | Technology |
|----------|------------|
| Language | Python |
| Frontend | Streamlit |
| AI Framework | LangChain |
| LLM | OpenAI GPT-4o Mini |
| Document Parsing | Unstructured.io |
| Vector Database | ChromaDB |
| Retrieval | BM25 + Semantic Search |
| Embeddings | OpenAI Embeddings |
| Environment | python-dotenv |
| Version Control | Git & GitHub |

---

## ⚙️ Project Workflow

1. Upload one or more PDF documents.
2. Parse text, tables, and images using **Unstructured.io**.
3. Split extracted content into semantic chunks.
4. Generate embeddings for each chunk.
5. Store embeddings and metadata in **ChromaDB**.
6. Convert the user's query into an embedding.
7. Perform **hybrid retrieval** (BM25 + vector similarity search).
8. Pass the retrieved context to GPT-4o Mini.
9. Generate a grounded response with document name and page number.

---

## 📁 Project Structure

```text
PROD_RAG/
│
├── app.py
├── multimodal_rag.py
├── README.md
├── requirements.txt
├── .gitignore
├── .env.example
│
├── chromadb/
├── notebooks/
├── screenshots/
├── styles/
├── temp/
├── tests/
└── docs/
```

---

## 🚀 Installation

Clone the repository

```bash
git clone https://github.com/yourusername/multimodal-rag-document-intelligence.git
cd multimodal-rag-document-intelligence
```

Create a virtual environment

```bash
python -m venv venv
```

Activate it

Windows

```bash
venv\Scripts\activate
```

Linux / macOS

```bash
source venv/bin/activate
```

Install dependencies

```bash
pip install -r requirements.txt
```

Create a `.env` file

```env
OPENAI_API_KEY=your_api_key
```

Run the application

```bash
streamlit run app.py
```

---

## 🎯 Use Cases

- Enterprise Knowledge Assistant
- Research Paper Analysis
- Academic Learning Assistant
- Financial Report Analysis
- Legal Document Search
- Internal Documentation Search
- Intelligent PDF Chatbot

---

