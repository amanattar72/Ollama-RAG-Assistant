from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_ollama import ChatOllama

from src.config import get_chat_model_name, get_ollama_base_url
from src.memory import add_ai_message, add_user_message, get_messages
from src.prompts import build_rag_prompt

def format_documents(documents: list[Document]) -> str:
    if not documents:
        return "No context was retrieved from the documents."
    parts: list[str] = []
    for number, document in enumerate(documents, start=1):
        parts.append(f"Chunk {number}:\n{document.page_content}")
    return "\n\n".join(parts)

def create_chat_model() -> ChatOllama:
    return ChatOllama(model=get_chat_model_name(), base_url=get_ollama_base_url(), temperature=0)

def build_rag_chain(retriever, chat_model=None):
    prompt = build_rag_prompt()
    model = create_chat_model() if chat_model is None else chat_model
    answer_chain = prompt | model | StrOutputParser()
    def add_retrieved_content(inputs: dict) -> dict:
        question = inputs["question"]
        source_documents = retriever.invoke(question)
        return {
            "question": question,
            "chat_history": inputs.get("chat_history", []),
            "context": format_documents(source_documents),
            "source_documents": source_documents,
        }
    return RunnableLambda(add_retrieved_content) | RunnablePassthrough.assign(answer=answer_chain)

def ask_question(question: str, chat_history: InMemoryChatMessageHistory, rag_chain) -> dict:
    cleaned_question = question.strip()
    if not cleaned_question:
        raise ValueError("Type a question before you submit.")
    result = rag_chain.invoke({
        "question": cleaned_question,
        "chat_history": get_messages(chat_history),
    })
    add_user_message(chat_history, cleaned_question)
    add_ai_message(chat_history, result["answer"])
    return {
        "answer": result["answer"],
        "source_documents": result["source_documents"],
    }