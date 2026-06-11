import os
import streamlit as st
from pathlib import Path
from src.config import (
    GOOGLE_API_KEY,
    validate_environment,
    logger
)
from src.pdf_processor import load_pdf_text, split_documents
from src.vector_store import (
    create_or_update_vector_store,
    load_existing_vector_store,
    clear_local_vector_store
)
from src.rag_chain import generate_rag_answer

# Set Streamlit Page Config
st.set_page_config(
    page_title="PDF RAG Intelligent Chatbot",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Premium UI Custom Styling (Aesthetics and Typography)
custom_css = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&display=swap');
    
    /* Global Styles */
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    /* Header Gradient Style */
    .header-container {
        background: linear-gradient(135deg, #4A154B 0%, #1A0D2E 100%);
        padding: 2.5rem;
        border-radius: 16px;
        margin-bottom: 2rem;
        color: white;
        box-shadow: 0 10px 30px rgba(74, 21, 75, 0.25);
        border: 1px solid rgba(255, 255, 255, 0.1);
        text-align: center;
    }
    .header-title {
        font-size: 2.8rem;
        font-weight: 700;
        margin: 0;
        letter-spacing: -0.5px;
        background: linear-gradient(90deg, #E0AAFF 0%, #FF99C8 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .header-subtitle {
        font-size: 1.1rem;
        font-weight: 300;
        margin-top: 0.5rem;
        opacity: 0.85;
    }
    
    /* Card design for Source Citations */
    .source-card {
        background-color: rgba(255, 255, 255, 0.05);
        border-left: 4px solid #E0AAFF;
        padding: 1rem;
        border-radius: 8px;
        margin-bottom: 0.8rem;
        border-top: 1px solid rgba(255, 255, 255, 0.05);
        border-right: 1px solid rgba(255, 255, 255, 0.05);
        border-bottom: 1px solid rgba(255, 255, 255, 0.05);
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.1);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    .source-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 16px rgba(138, 43, 226, 0.2);
    }
    .source-header {
        font-weight: 600;
        color: #E0AAFF;
        font-size: 0.9rem;
        margin-bottom: 0.4rem;
        display: flex;
        justify-content: space-between;
    }
    .source-content {
        font-size: 0.85rem;
        color: #E0E0E0;
        line-height: 1.4;
        font-style: italic;
    }
    
    /* Sidebar premium buttons & status */
    .status-badge {
        display: inline-block;
        padding: 0.25rem 0.75rem;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: 600;
        text-align: center;
        margin-bottom: 1rem;
    }
    .status-active {
        background-color: rgba(46, 204, 113, 0.15);
        color: #2ecc71;
        border: 1px solid rgba(46, 204, 113, 0.3);
    }
    .status-inactive {
        background-color: rgba(231, 76, 60, 0.15);
        color: #e74c3c;
        border: 1px solid rgba(231, 76, 60, 0.3);
    }
</style>
"""
st.markdown(custom_css, unsafe_allow_html=True)

# ----------------- SESSION STATE INIT -----------------
if "vector_store" not in st.session_state:
    # Attempt to load a pre-existing vector store from disk
    st.session_state.vector_store = load_existing_vector_store()

if "messages" not in st.session_state:
    st.session_state.messages = []

if "api_validated" not in st.session_state:
    # Run initial validation based on .env
    st.session_state.api_validated = validate_environment()

# Provide a fallback API key configured via the UI if not set in .env
if not st.session_state.api_validated and "temp_api_key" in st.session_state:
    if st.session_state.temp_api_key:
        os.environ["GOOGLE_API_KEY"] = st.session_state.temp_api_key
        st.session_state.api_validated = True

# ----------------- SIDEBAR INTERFACE -----------------
with st.sidebar:
    st.title("⚙️ RAG Dashboard")
    
    # 1. API Status and Input fallback
    st.subheader("Google Gemini API")
    if st.session_state.api_validated:
        st.markdown('<span class="status-badge status-active">● API Configuration Ready</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="status-badge status-inactive">● API Key Missing</span>', unsafe_allow_html=True)
        user_key = st.text_input(
            "Enter Gemini API Key:", 
            type="password", 
            help="Your key will only be used locally during this session.",
            key="temp_key_input"
        )
        if st.button("Apply Key"):
            if user_key.strip():
                os.environ["GOOGLE_API_KEY"] = user_key.strip()
                st.session_state.api_validated = True
                # Re-check vector store loading now that key is active
                st.session_state.vector_store = load_existing_vector_store()
                st.rerun()
            else:
                st.error("Please enter a valid key.")
                
    st.markdown("---")
    
    # 2. Document Ingestion Section
    st.subheader("📁 Documents Panel")
    uploaded_files = st.file_uploader(
        "Upload one or more PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        help="Supports files up to 200MB."
    )
    
    # Active processing triggers
    if uploaded_files:
        if not st.session_state.api_validated:
            st.warning("Please configure your Google API Key before processing documents.")
        else:
            if st.button("🚀 Process & Ingest PDFs", use_container_width=True):
                with st.spinner("Parsing PDFs and generating embeddings..."):
                    all_documents = []
                    error_occured = False
                    
                    for uploaded_file in uploaded_files:
                        try:
                            # Pass the Streamlit BytesIO wrapper directly into the loader
                            docs = load_pdf_text(uploaded_file, uploaded_file.name)
                            all_documents.extend(docs)
                        except Exception as e:
                            logger.error(f"Error loading {uploaded_file.name}: {str(e)}")
                            st.error(f"Failed to load {uploaded_file.name}: {str(e)}")
                            error_occured = True
                            
                    if all_documents:
                        try:
                            # Split document text into chunks
                            chunks = split_documents(all_documents)
                            
                            # Vectorize and save locally
                            db = create_or_update_vector_store(chunks)
                            st.session_state.vector_store = db
                            
                            st.success(f"Ingested {len(uploaded_files)} PDF(s) into database! ({len(chunks)} chunks created)")
                        except Exception as e:
                            logger.error(f"Error indexing documents: {str(e)}")
                            st.error(f"Error saving to vector store: {str(e)}")
                            error_occured = True
                            
    st.markdown("---")
    
    # 3. DB Utility Management
    st.subheader("🧹 System Utilities")
    if st.button("Reset Knowledge Base", type="primary", use_container_width=True):
        try:
            clear_local_vector_store()
            st.session_state.vector_store = None
            st.session_state.messages = []
            st.success("Vector database index cleared successfully.")
            st.rerun()
        except Exception as e:
            st.error(f"Failed to reset: {str(e)}")

# ----------------- MAIN APP PAGE -----------------
# Styled Header Container
st.markdown(
    """
    <div class="header-container">
        <h1 class="header-title">📚 PDF RAG Intelligent Chatbot</h1>
        <p class="header-subtitle">Analyze, search, and synthesize information from multiple PDF sources in real-time.</p>
    </div>
    """, 
    unsafe_allow_html=True
)

# Verify API configuration before proceeding to main layout
if not st.session_state.api_validated:
    st.info("ℹ️ **To begin**: Configure your Google API key in the sidebar or save it in your project's `.env` configuration file.")
    st.stop()

# Information Display if Database is empty
if st.session_state.vector_store is None:
    st.info("💡 **Ready to index**: Upload your first PDF document using the **Documents Panel** on the left and click **Process & Ingest PDFs** to initialize the chat.")
    st.stop()

# ----------------- CHAT MODULE -----------------
# Render chat history from session state
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        
        # Render references if available in assistant responses
        if msg["role"] == "assistant" and "sources" in msg and msg["sources"]:
            with st.expander("🔍 View Referenced Sources", expanded=False):
                for source in msg["sources"]:
                    filename = source.get("filename", "Unknown Document")
                    page = source.get("page", "Unknown")
                    content = source.get("content", "")
                    
                    st.markdown(
                        f"""
                        <div class="source-card">
                            <div class="source-header">
                                <span>📄 {filename}</span>
                                <span>Page {page}</span>
                            </div>
                            <div class="source-content">
                                "{content}"
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

# Prompt Input
if user_prompt := st.chat_input("Ask a question about your uploaded documents:"):
    
    # Display user message in chat container
    with st.chat_message("user"):
        st.markdown(user_prompt)
    st.session_state.messages.append({"role": "user", "content": user_prompt})
    
    # Generate response
    with st.chat_message("assistant"):
        response_placeholder = st.empty()
        with st.spinner("Synthesizing answer from sources..."):
            result = generate_rag_answer(user_prompt, st.session_state.vector_store)
            
            answer = result["answer"]
            source_docs = result["source_documents"]
            
            # Render response
            response_placeholder.markdown(answer)
            
            # Format and list source references
            sources_to_save = []
            if source_docs:
                with st.expander("🔍 View Referenced Sources", expanded=True):
                    for doc in source_docs:
                        filename = doc.metadata.get("source", "Unknown Document")
                        page = doc.metadata.get("page", "Unknown")
                        content = doc.page_content.strip()
                        
                        source_info = {
                            "filename": filename,
                            "page": page,
                            "content": content
                        }
                        sources_to_save.append(source_info)
                        
                        st.markdown(
                            f"""
                            <div class="source-card">
                                <div class="source-header">
                                    <span>📄 {filename}</span>
                                    <span>Page {page}</span>
                                </div>
                                <div class="source-content">
                                    "{content}"
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True
                        )
            
            # Save assistant message to session state history
            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "sources": sources_to_save
            })
