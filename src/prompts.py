from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

SYSTEM_PROMPT = (
    "You answer questions for a beginner retrieval-augmented generation demo.\n"
    "Use only the context below and the earlier messages in this conversation.\n"
    "If the context does not contain the answer, say exactly: "
    "The information is not available in the uploaded documents.\n"
    "Do not invent facts and do not use outside knowledge.\n\n"
    "Context:\n{context}"
)

def build_rag_prompt() -> ChatPromptTemplate:
    return ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{question}"),
    ])