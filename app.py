import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
import streamlit as st
from src.config import SAMPLE_DOCUMENT_NAME, validate_configuration
from src.document_loader import load_text_documents
from src.embeddings import create_embeddings
from src.memory import clear_history, create_chat_history
from src.rag_chain import ask_question, build_rag_chain
from src.retriever import create_retriever
from src.text_splitter import split_documents
from src.vector_store import create_vector_store

def safe_error_text(error: Exception, fallback: str) -> str:
    if isinstance(error, (ValueError, FileNotFoundError, RuntimeError)):
        return str(error)
    return fallback

def show_sources(documents: list) -> None:
    with st.expander("Source chunks used for this answer"):
        if not documents:
            st.caption("No source chunks were retrieved.")
            return
        for number, document in enumerate(documents, start=1):
            source_name = Path(
                str(document.metadata.get("source", "unknown"))
            ).name
            st.markdown(
                f"**Chunk {number}** from `{source_name}`"
            )
            st.write(document.page_content)

def display_message(message: dict) -> None:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant":
            show_sources(message.get("sources", []))

@st.cache_resource(
    show_spinner="Loading document and building FAISS index..."
)
def load_rag_pipeline() -> dict:
    validate_configuration()
    documents = load_text_documents()
    chunks = split_documents(documents)
    embeddings = create_embeddings()
    vector_store = create_vector_store(
        chunks,
        embeddings
    )
    retriever = create_retriever(vector_store)
    rag_chain = build_rag_chain(retriever)
    return {
        "rag_chain": rag_chain,
        "chunk_count": len(chunks),
        "source_name": SAMPLE_DOCUMENT_NAME,
    }

def ensure_session_state() -> None:
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = create_chat_history()
    if "messages" not in st.session_state:
        st.session_state.messages = []

def main() -> None:
    st.set_page_config(
        page_title="Ollama RAG Assistant",
        page_icon="📚",
        layout="centered"
    )
    st.title("Ollama RAG Assistant")
    st.caption(
        "A document-based AI assistant powered by "
        "LangChain, Ollama and FAISS."
    )
    ensure_session_state()
    pipeline = None
    startup_error = None

    try:
        pipeline = load_rag_pipeline()
    except Exception as error:
        startup_error = error

    with st.sidebar:
        st.header("About this app")
        st.write(
            "A local RAG application that retrieves information "
            "from your knowledge document using Ollama."
        )
        st.divider()
        st.subheader("Model Configuration")
        st.write("**Provider:** Ollama")
        st.write("**Chat Model:** qwen3.5:4b")
        st.write("**Base URL:** localhost:11434")
        st.write("**Vector Database:** FAISS")
        st.divider()
        st.subheader("Knowledge Source")
        source_name = (
            pipeline["source_name"]
            if pipeline
            else SAMPLE_DOCUMENT_NAME
        )
        st.write(source_name)
        if pipeline:
            st.write(
                f"**Document Chunks:** {pipeline['chunk_count']}"
            )
        else:
            st.write("Document chunks: Not available")
        st.divider()
        if st.button("Clear Chat", use_container_width=True):

            clear_history(st.session_state.chat_history)

            st.session_state.messages = []

            st.rerun()
        st.caption(
            "Clears conversation history without rebuilding "
            "the FAISS index."
        )
        st.divider()
        st.subheader("RAG Pipeline")
        st.markdown(
            """
1. Load the knowledge document.
2. Split text into overlapping chunks.
3. Generate embeddings using Ollama.
4. Store embeddings in FAISS.
5. Retrieve relevant document chunks.
6. Generate an answer using the Ollama LLM.
"""
        )
        st.divider()
        st.caption("Powered by LangChain + Ollama")
    if startup_error is not None:
        st.error(
            "Unable to initialize the RAG application.\n\n"
            + safe_error_text(
                startup_error,
                "Check your Ollama installation, model names, "
                "Base URL and internet connection if required."
            )
        )
        st.info(
            "Make sure Ollama is running and the required "
            "models are downloaded."
        )
        st.code(
            "ollama serve\n"
            "ollama pull qwen3:4b"
        )
        st.stop()
    for message in st.session_state.messages:
        display_message(message)

    question = st.chat_input(
        "Ask a question about the sample document..."
    )
    if not question:
        return
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner(
                "Searching documents and generating response..."
            ):

                result = ask_question(
                    question,
                    st.session_state.chat_history,
                    pipeline["rag_chain"]
                )
            answer = result["answer"]
            sources = result["source_documents"]
            st.markdown(answer)
            show_sources(sources)

        except Exception as error:
            st.error(
                safe_error_text(
                    error,
                    "Unable to generate a response. "
                    "Check whether Ollama is running and "
                    "the configured models are available."
                )
            )
            return
            
    st.session_state.messages.append(
        {
            "role": "user",
            "content": question
        }
    )
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer,
            "sources": sources
        }
    )

if __name__ == "__main__":
    main()