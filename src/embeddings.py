from langchain_ollama import OllamaEmbeddings
from src.config import get_embedding_model_name, get_ollama_base_url

def create_embeddings() -> OllamaEmbeddings:
    return OllamaEmbeddings(model=get_embedding_model_name(), base_url=get_ollama_base_url())