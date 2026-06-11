import os
import logging
from pathlib import Path
from dotenv import load_dotenv

# Set up logging configuration
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("pdf-rag-chatbot")

# Load variables from .env file
load_dotenv()

# Project root path calculation
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Retrieve Google API Key
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")


# Local vector database storage directory path
FAISS_DB_DIR = os.getenv("FAISS_DB_DIR", "faiss_index")
FAISS_INDEX_PATH = PROJECT_ROOT / FAISS_DB_DIR

# Text splitting configurations
try:
    CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
    CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "200"))
except ValueError:
    logger.warning("Invalid chunk size or overlap in .env. Falling back to default (1000/200).")
    CHUNK_SIZE = 1000
    CHUNK_OVERLAP = 200

# Constants for AI Models
# Using Gemini 2.5 Flash as the standard LLM for generating responses
GEMINI_LLM_MODEL = "gemini-2.5-flash"
# Google Generative AI Embeddings default model
GOOGLE_EMBEDDINGS_MODEL = "models/gemini-embedding-001"

def validate_environment() -> bool:
    """
    Validates that necessary API keys and settings are loaded.
    Returns:
        bool: True if validation is successful, False otherwise.
    """
    if not GOOGLE_API_KEY:
        logger.error("GOOGLE_API_KEY environment variable is missing.")
        return False
    
    logger.info("Environment variables loaded and validated successfully.")
    return True
