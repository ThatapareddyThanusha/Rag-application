import os
from typing import List, Optional
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
from src.config import (
    GOOGLE_API_KEY,
    GOOGLE_EMBEDDINGS_MODEL,
    FAISS_INDEX_PATH,
    logger
)

def get_embeddings_model() -> GoogleGenerativeAIEmbeddings:
    """
    Initializes and returns the Google Generative AI Embeddings model wrapper.
    """
    if not GOOGLE_API_KEY:
        raise ValueError("GOOGLE_API_KEY environment variable is not set. Can't initialize embeddings.")
        
    return GoogleGenerativeAIEmbeddings(
        model=GOOGLE_EMBEDDINGS_MODEL,
        google_api_key=GOOGLE_API_KEY
    )

def create_or_update_vector_store(chunks: List[Document]) -> FAISS:
    """
    Takes text chunks, calculates embeddings, and creates a new FAISS vector store
    index or appends chunks to an existing database if one is persisted on disk.
    
    Args:
        chunks: List of chunked Document objects.
        
    Returns:
        FAISS: The updated or newly created FAISS vector store instance.
    """
    embeddings = get_embeddings_model()
    
    # If a vector store already exists on disk, we load it and add documents
    if os.path.exists(FAISS_INDEX_PATH) and os.path.isdir(FAISS_INDEX_PATH):
        try:
            logger.info(f"Loading existing FAISS index from {FAISS_INDEX_PATH}")
            # allow_dangerous_deserialization=True is required because FAISS loading deserializes pickle files.
            # This is safe since the file is created locally by our own run.
            db = FAISS.load_local(
                folder_path=str(FAISS_INDEX_PATH),
                embeddings=embeddings,
                allow_dangerous_deserialization=True
            )
            logger.info(f"Adding {len(chunks)} new chunks to the existing FAISS database.")
            db.add_documents(chunks)
            db.save_local(str(FAISS_INDEX_PATH))
            logger.info("Successfully saved updated FAISS database to disk.")
            return db
        except Exception as e:
            logger.error(f"Failed to load or update existing FAISS index: {str(e)}. Creating new index.", exc_info=True)
            # If error, proceed to create new index
            
    # Create new database index
    try:
        logger.info(f"Creating new FAISS vector store index with {len(chunks)} chunks.")
        db = FAISS.from_documents(chunks, embeddings)
        db.save_local(str(FAISS_INDEX_PATH))
        logger.info(f"Successfully created and saved new FAISS database to disk at {FAISS_INDEX_PATH}.")
        return db
    except Exception as e:
        logger.error(f"Error occurred while creating FAISS vector store: {str(e)}", exc_info=True)
        raise RuntimeError(f"Failed to create FAISS vector store: {str(e)}") from e

def load_existing_vector_store() -> Optional[FAISS]:
    """
    Loads and returns the existing local FAISS vector store index if it exists.
    
    Returns:
        Optional[FAISS]: The FAISS instance if found, else None.
    """
    if os.path.exists(FAISS_INDEX_PATH) and os.path.isdir(FAISS_INDEX_PATH):
        try:
            logger.info(f"Attempting to load saved FAISS index from {FAISS_INDEX_PATH}")
            embeddings = get_embeddings_model()
            db = FAISS.load_local(
                folder_path=str(FAISS_INDEX_PATH),
                embeddings=embeddings,
                allow_dangerous_deserialization=True
            )
            logger.info("FAISS index successfully loaded.")
            return db
        except Exception as e:
            logger.error(f"Failed to load FAISS index from disk: {str(e)}", exc_info=True)
            return None
            
    logger.info("No persisted FAISS index found on disk.")
    return None

def clear_local_vector_store() -> None:
    """
    Deletes the local FAISS index files if they exist.
    """
    if os.path.exists(FAISS_INDEX_PATH):
        logger.info(f"Clearing local vector store at: {FAISS_INDEX_PATH}")
        try:
            import shutil
            shutil.rmtree(FAISS_INDEX_PATH)
            logger.info("Local vector store cleared successfully.")
        except Exception as e:
            logger.error(f"Failed to delete FAISS index directory: {str(e)}", exc_info=True)
            raise RuntimeError(f"Failed to clear vector store: {str(e)}") from e
