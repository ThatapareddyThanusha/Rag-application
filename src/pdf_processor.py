import io
from typing import List, Union, BinaryIO
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from src.config import logger, CHUNK_SIZE, CHUNK_OVERLAP

def load_pdf_text(file_source: Union[str, BinaryIO], filename: str) -> List[Document]:
    """
    Reads a PDF file from a file path or file-like binary stream,
    extracts text from each page, and returns a list of Document objects.
    
    Args:
        file_source: Path to the PDF file or a file-like object.
        filename: Name of the file (used for metadata tracking).
        
    Returns:
        List[Document]: A list of documents representing each page of the PDF.
    """
    documents = []
    try:
        logger.info(f"Starting text extraction for PDF file: {filename}")
        reader = PdfReader(file_source)
        
        for page_idx, page in enumerate(reader.pages):
            text = page.extract_text()
            if text and text.strip():
                # Store metadata referencing filename and page index (1-indexed for readability)
                metadata = {
                    "source": filename,
                    "page": page_idx + 1
                }
                documents.append(Document(page_content=text, metadata=metadata))
                
        logger.info(f"Successfully extracted {len(documents)} pages of text from {filename}")
    except Exception as e:
        logger.error(f"Error extracting text from PDF file {filename}: {str(e)}", exc_info=True)
        raise RuntimeError(f"Failed to process PDF {filename}: {str(e)}") from e
        
    return documents

def split_documents(documents: List[Document]) -> List[Document]:
    """
    Splits a list of Document objects into smaller text chunks using RecursiveCharacterTextSplitter.
    
    Args:
        documents: List of raw document pages.
        
    Returns:
        List[Document]: List of chunked documents.
    """
    logger.info(f"Splitting {len(documents)} document pages into chunks (size: {CHUNK_SIZE}, overlap: {CHUNK_OVERLAP}).")
    
    # Using RecursiveCharacterTextSplitter to maintain logical structure
    # of paragraphs, sentences, and words where possible.
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        separators=["\n\n", "\n", " ", ""]
    )
    
    try:
        chunks = text_splitter.split_documents(documents)
        logger.info(f"Splitting complete. Created {len(chunks)} chunks from source documents.")
        return chunks
    except Exception as e:
        logger.error(f"Error occurred during document splitting: {str(e)}", exc_info=True)
        raise RuntimeError(f"Failed to split text chunks: {str(e)}") from e
