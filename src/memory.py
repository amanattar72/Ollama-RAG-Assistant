import warnings
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

def create_chat_history() -> InMemoryChatMessageHistory:
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*InMemoryChatMessageHistory.*")
    return InMemoryChatMessageHistory()

def get_messages(chat_history: InMemoryChatMessageHistory) -> list[BaseMessage]:
    return list(chat_history.messages)

def add_user_message(chat_history: InMemoryChatMessageHistory, message: str) -> None:
    chat_history.add_messages([HumanMessage(content=message)])

def add_ai_message(chat_history: InMemoryChatMessageHistory, message: str) -> None:
    chat_history.add_messages([AIMessage(content=message)])

def clear_history(chat_history: InMemoryChatMessageHistory) -> None:
    chat_history.clear()