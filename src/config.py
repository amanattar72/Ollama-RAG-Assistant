import os
from pathlib import Path
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIRECTORY = PROJECT_ROOT / "data"
SAMPLE_DOCUMENT_NAME = "sample_document.txt"

CHUNK_SIZE = 800
CHUNK_OVERLAP = 120

def _load_environment() -> None:
    load_dotenv(PROJECT_ROOT / ".env", override=False)

def _read_required_setting(name: str, help_text: str) -> str:
    _load_environment()
    value = os.getenv(name, "").strip()
    if not value:
        raise ValueError(help_text)
    return value

def get_ollama_base_url() -> str:
    return _read_required_setting(
        "BASE_URL",
        "Your base url is missing.",
    )

def get_chat_model_name() -> str:
    return _read_required_setting(
        "OLLAMA_MODEL",
        "Ollama model is missing.",
    )

def get_embedding_model_name() -> str:
    return _read_required_setting(
        "OLLAMA_EMBEDDINGS_MODEL",
        "Embedding model is missing.",
    )

def validate_configuration() -> None:
    get_ollama_base_url()
    get_chat_model_name()
    get_embedding_model_name()