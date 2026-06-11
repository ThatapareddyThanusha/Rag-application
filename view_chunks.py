# view_chunks.py

from langchain_community.vectorstores import FAISS
from src.vector_store import get_embeddings_model
from src.config import FAISS_INDEX_PATH

db = FAISS.load_local(
    str(FAISS_INDEX_PATH),
    get_embeddings_model(),
    allow_dangerous_deserialization=True
)

docs = db.docstore._dict

print(f"\nTotal Chunks = {len(docs)}\n")

for i, doc in enumerate(docs.values(), start=1):
    print("=" * 50)
    print(f"Chunk {i}")
    print("=" * 50)
    print(doc.page_content)
    print()
    