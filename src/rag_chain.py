from typing import Dict, Any, List
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.vectorstores import FAISS
from src.config import (
    GOOGLE_API_KEY,
    GEMINI_LLM_MODEL,
    logger
)

# Define custom instructions for Gemini assistant to prevent hallucination
QA_PROMPT_TEMPLATE = """You are a helpful, expert reading assistant. Use the following pieces of retrieved context to answer the user's question. 

If you do not know the answer, or if the answer cannot be found or inferred from the context below, state clearly: "I cannot find the answer in the uploaded documents." Do not make up facts or use outside knowledge.

Context:
---------------------
{context}
---------------------

Question: {question}

Answer:"""

def generate_rag_answer(query: str, db: FAISS, search_k: int = 4) -> Dict[str, Any]:
    """
    Retrieves matching documents from the vector database and generates a response
    using Gemini 2.5 Flash.
    
    Args:
        query: User input query string.
        db: FAISS vector database object.
        search_k: Number of relevant chunks to retrieve.
        
    Returns:
        Dict[str, Any]: Contains 'answer' (str) and 'source_documents' (List[Document]).
    """
    try:
        logger.info(f"Retrieving top {search_k} documents for query: '{query}'")
        retriever = db.as_retriever(search_kwargs={"k": search_k})
        
        # Invoke retriever to get list of source documents
        source_docs: List[Document] = retriever.invoke(query)
        logger.info(f"Retrieved {len(source_docs)} documents from FAISS.")
        
        # Format retrieval context with chunk separator
        formatted_context_list = []
        for i, doc in enumerate(source_docs):
            filename = doc.metadata.get("source", "Unknown PDF")
            page_num = doc.metadata.get("page", "Unknown")
            doc_context = f"[Document: {filename} | Page: {page_num}]\n{doc.page_content}"
            formatted_context_list.append(doc_context)
            
        context_str = "\n\n---\n\n".join(formatted_context_list)
        
        # Create LLM instance
        # Gemini 2.5 Flash handles fast retrieval and synthesis efficiently
        llm = ChatGoogleGenerativeAI(
            model=GEMINI_LLM_MODEL,
            google_api_key=GOOGLE_API_KEY,
            temperature=0.2
        )
        
        # Format prompt with retrieved text
        prompt = ChatPromptTemplate.from_template(QA_PROMPT_TEMPLATE)
        formatted_prompt = prompt.format_messages(
            context=context_str,
            question=query
        )
        
        logger.info("Calling Gemini 2.5 Flash model for response generation.")
        response = llm.invoke(formatted_prompt)
        logger.info("Successfully generated response from LLM.")
        
        return {
            "answer": response.content,
            "source_documents": source_docs
        }
        
    except Exception as e:
        logger.error(f"Error executing RAG sequence: {str(e)}", exc_info=True)
        return {
            "answer": f"An error occurred while generating the answer: {str(e)}",
            "source_documents": []
        }
