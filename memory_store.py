"""
memory_store.py — Per-user conversation memory
Each WhatsApp number gets its own message history.
"""

from threading import Lock
from langchain_community.chat_message_histories import ChatMessageHistory

_memories: dict = {}
_lock = Lock()

MAX_SESSIONS = 1000


def get_or_create_memory(user_id: str) -> ChatMessageHistory:
    with _lock:
        if user_id not in _memories:
            if len(_memories) >= MAX_SESSIONS:
                oldest = next(iter(_memories))
                del _memories[oldest]
            _memories[user_id] = ChatMessageHistory()
        return _memories[user_id]


def clear_memory(user_id: str):
    with _lock:
        if user_id in _memories:
            del _memories[user_id]


def active_sessions() -> int:
    return len(_memories)
