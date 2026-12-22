from pathlib import Path
from langchain_community.document_loaders import TextLoader
from langchain_core.documents import Document
from src.config import DATA_DIRECTORY

def load_text_document(file_path: str | Path) -> list[Document]:
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Could not find the knowledge document at {path}. "
        "Check that the file exists inside the data folder.")
    if path.stat().st_size == 0:
        raise ValueError(f"The knowledge document at {path} is empty. Add some text and try again.")
    try:
        documents = TextLoader(str(path), encoding="utf-8").load()
    except Exception as error:
        raise RuntimeError(f"The text file at {path} could not be read. Save it as UTF-8 and try again.") from error
    if not documents or not documents[0].page_content.strip():
        raise ValueError(f"The knowledge document at {path} has no readable text.")
    return documents

def load_text_documents(directory: str | Path | None = None) -> list[Document]:
    folder = Path(directory) if directory is not None else DATA_DIRECTORY
    if not folder.is_dir():
        raise FileNotFoundError(
            f"Could not find the knowledge folder at {folder}. "
            "Create the data folder and add a .txt file."
        )
    text_files = sorted(folder.glob("*.txt"))
    if not text_files:
        raise FileNotFoundError(
            f"No .txt files were found in {folder}. "
            "Add sample_document.txt and start the app again."
        )
    documents: list[Document] = []
    for text_file in text_files:
        documents.extend(load_text_document(text_file))
    return documents