from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

def create_vector_store(chunks: list[Document], embeddings: Embeddings) -> FAISS:
    if not chunks:
        raise ValueError("Cannot build a FAISS index because there are no document chunks. "
        "Check that the text file loaded and was split successfully.")
    return FAISS.from_documents(chunks, embeddings)