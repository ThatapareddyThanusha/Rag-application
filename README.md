# PDF RAG Chatbot

A production-grade Retrieval-Augmented Generation (RAG) chatbot application that lets users upload multiple PDF documents and query their contents interactively.

Built using **Python 3.12**, **LangChain**, **Streamlit**, **FAISS** (vector index), and **Google Gemini 2.5 Flash** (via Google Generative AI Embeddings).

---

## Features
- **Multi-PDF Ingestion**: Upload multiple PDFs concurrently.
- **Persistent Local Store**: Embeddings are persisted in a local FAISS index, eliminating the need to reprocess uploaded PDFs after application restarts.
- **Detailed Sources Panel**: View exactly which passages (chunks) and pages were referenced by the AI to answer the query.
- **Clean Streamlit UI**: User-friendly chat interface with visual status indicators, side-panel dashboard, and error handlers.

---

## Setup & Run Instructions

### Prerequisites
- Python 3.12+
- `uv` package manager (recommended) or `pip`
- Google Gemini API Key

### Installation

1. **Clone or Navigate to the Directory**:
   ```bash
   cd C:\Users\thanu\.gemini\antigravity\scratch\pdf-rag-chatbot
   ```

2. **Configure Environment Variables**:
   Create a `.env` file by copying the example file:
   ```bash
   copy .env.example .env
   ```
   Open `.env` and fill in your Gemini API key:
   ```env
   GOOGLE_API_KEY=your_actual_gemini_api_key
   ```

3. **Install Dependencies**:
   If using `uv` (recommended):
   ```bash
   uv sync
   ```
   Or if using standard `pip`:
   ```bash
   pip install -e .
   ```

### Running the Application

Launch the Streamlit dashboard:
```bash
uv run streamlit run src/main.py
```
Or with standard python environment activated:
```bash
streamlit run src/main.py
```

---

## Architecture and Data Flow

### Ingestion Flow
1. **Upload**: User uploads files via Streamlit.
2. **Text Parsing**: `pypdf` extracts text from each PDF page.
3. **Chunking**: `RecursiveCharacterTextSplitter` divides text using hierarchical separators (`\n\n`, `\n`, ` `, `""`) ensuring logical grouping within `CHUNK_SIZE` limit.
4. **Embeddings**: Text chunks are passed to `GoogleGenerativeAIEmbeddings` using the model `text-embedding-004`.
5. **Storage**: FAISS indexes are saved locally in the `faiss_index/` directory.

### Query Flow
1. **User Prompt**: User inputs a question.
2. **Retrieve**: FAISS vector database retrieves the top similarity-ranked chunks relevant to the user query.
3. **Synthesize**: Chunks and questions are compiled into a custom prompt template.
4. **Respond**: `Gemini 2.5 Flash` generates a response. Streamlit displays the response alongside detailed references citing exact page numbers and document names.


---------------------------------------------------------------------

# Implementation Plan: PDF RAG Chatbot

This document details the architecture, design, and implementation plan for the **PDF RAG Chatbot** project.

---

## 1. High-Level Architecture

The application is structured into a clean three-tier architecture:

1. **Presentation Layer (Streamlit UI)**:
   - Handles file uploading, question input, status reporting, and markdown display of the answer and retrieved source chunks.
2. **Logic Layer (LangChain RAG Orchestrator)**:
   - Coordinates document processing, text splitting, retrieval strategies, and conversational QA chains.
3. **Storage & AI Layer (FAISS & Gemini API)**:
   - **FAISS**: Local vector database storing document chunks and their embedded vectors.
   - **Google Generative AI Embeddings**: Converts text chunks and search queries into vectors.
   - **Gemini 2.5 Flash**: Generates contextual, retrieval-augmented answers.

---

## 2. End-to-End Workflow & Data Flow

Below is the workflow showing the two main pipelines: ingestion and retrieval.

### Data Flow Diagram

```
[ Ingestion Pipeline ]
+-------------------+      +-----------------------+      +-------------------------------+
| Upload PDF(s)     | ---> | Extract Text (PyPDF)  | ---> | Chunk Text (Recursive Split)  |
+-------------------+      +-----------------------+      +-------------------------------+
                                                                          |
                                                                          v
+-------------------+      +-----------------------+      +-------------------------------+
| Local FAISS DB    | <--- | Create FAISS Index    | <--- | Generate Embeddings           |
| (Saved to disk)   |      |                       |      | (Google GenAI Embeddings)     |
+-------------------+      +-----------------------+      +-------------------------------+

[ Retrieval & Generation Pipeline ]
+-------------------+      +-----------------------+      +-------------------------------+
| User Question     | ---> | Embed Query           | ---> | Query FAISS Retreiver         |
+-------------------+      +-----------------------+      +-------------------------------+
                                                                          |
                                                                          v
+-------------------+      +-----------------------+      +-------------------------------+
| Streamlit UI      | <--- | Gemini 2.5 Flash      | <--- | Construct QA Prompt           |
| (Answer + Sources)|      | (Generate Answer)     |      | (Query + Top K Chunks)        |
+-------------------+      +-----------------------+      +-------------------------------+
```

---

## 3. Folder Structure

The project will be located at `C:\Users\thanu\.gemini\antigravity\scratch\pdf-rag-chatbot`.
The recommended structure is as follows:

```
pdf-rag-chatbot/
├── .env.example
├── .gitignore
├── pyproject.toml
├── README.md
└── src/
    ├── __init__.py
    ├── main.py            # Streamlit application entry point
    ├── config.py          # Configuration & API Key validation
    ├── pdf_processor.py   # PDF text extraction & recursive text splitting
    ├── vector_store.py    # Embeddings generation, FAISS index creation & management
    └── rag_chain.py       # LangChain retrieval QA chain logic
```

---

## 4. Package List

We will manage dependencies using `uv`. The primary packages include:

| Package | Purpose |
| :--- | :--- |
| `streamlit` | User interface and file upload component. |
| `langchain` | RAG orchestration framework. |
| `langchain-community` | Integrations, specifically for the FAISS vector database wrapper. |
| `langchain-google-genai` | API wrapper for Gemini models and Google Embeddings. |
| `faiss-cpu` | In-memory vector database storage. |
| `pypdf` | Efficient PDF parsing and text extraction. |
| `python-dotenv` | Loads configuration and environment variables from a `.env` file. |

---

## 5. File Descriptions

- **`pyproject.toml`**: Configures the project, Python version (3.12), and lists all necessary dependencies managed via `uv`.
- **`.env.example`**: Defines placeholder variables (e.g., `GOOGLE_API_KEY`) for easy configuration setups.
- **`src/config.py`**: Validates the presence of required environment keys (like `GOOGLE_API_KEY`) and exports constants (chunk size, chunk overlap, model names).
- **`src/pdf_processor.py`**: Houses the logic for processing list of uploaded PDF files into list of documents and splitting them using `RecursiveCharacterTextSplitter`.
- **`src/vector_store.py`**: Coordinates embedding calculation using `GoogleGenerativeAIEmbeddings` and creates or updates a local `FAISS` index stored on disk.
- **`src/rag_chain.py`**: Connects the retriever and `ChatGoogleGenerativeAI` (Gemini 2.5 Flash) via LangChain's chains, including a custom system prompt instruction.
- **`src/main.py`**: Streamlit app with upload buttons, chat text inputs, state management (session state for conversation history), loading indicators, and error-handling popups.

---

## 6. Proposed Changes

All components will be created as new files under the `pdf-rag-chatbot` directory inside the scratch workspace:

### [NEW] Configuration and Environment Setup
* #### [NEW] [.env.example](file:///C:/Users/thanu/.gemini/antigravity/scratch/pdf-rag-chatbot/.env.example)
* #### [NEW] [pyproject.toml](file:///C:/Users/thanu/.gemini/antigravity/scratch/pdf-rag-chatbot/pyproject.toml)
* #### [NEW] [config.py](file:///C:/Users/thanu/.gemini/antigravity/scratch/pdf-rag-chatbot/src/config.py)

### [NEW] Backend RAG Components
* #### [NEW] [pdf_processor.py](file:///C:/Users/thanu/.gemini/antigravity/scratch/pdf-rag-chatbot/src/pdf_processor.py)
* #### [NEW] [vector_store.py](file:///C:/Users/thanu/.gemini/antigravity/scratch/pdf-rag-chatbot/src/vector_store.py)
* #### [NEW] [rag_chain.py](file:///C:/Users/thanu/.gemini/antigravity/scratch/pdf-rag-chatbot/src/rag_chain.py)

### [NEW] UI Component
* #### [NEW] [main.py](file:///C:/Users/thanu/.gemini/antigravity/scratch/pdf-rag-chatbot/src/main.py)

---

## 7. Verification Plan

### Automated Tests
- Since this is a lightweight frontend application, verification will focus on validation runs. We will write a sanity-check CLI script if needed, or directly perform interactive validation.

### Manual Verification
1. Run the Streamlit UI locally using: `uv run streamlit run src/main.py`
2. Test configuration check: Run without `GOOGLE_API_KEY` in `.env` and verify Streamlit displays an input field or a clear error.
3. Ingesting PDFs: Upload a multi-page PDF document and verify the ingestion success state.
4. Answering queries: Ask factual questions directly answered in the PDF and evaluate:
   - Relevance of the generated response.
   - Display of correct document sources (page number, filename, source text snippet).
5. Robustness check: Ask off-topic questions, upload empty/invalid files, and evaluate graceful error recovery.
