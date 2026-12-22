from langchain_community.vectorstores import FAISS
from langchain_core.vectorstores import VectorStoreRetriever

DEFAULT_RETRIEVER_K = 3

def create_retriever(vector_store: FAISS, k: int = DEFAULT_RETRIEVER_K) -> VectorStoreRetriever:
    if k < 1:
        raise ValueError("k must be at least 1 so the retriever can return a chunk.")
    return vector_store.as_retriever(search_type="similarity", search_kwargs={"k": k})