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
