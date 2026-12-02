from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any

from config import LabConfig, load_config
from memory_store import PROFILE_FIELDS, estimate_tokens, extract_profile_updates
from model_provider import build_chat_model
from vi_text import normalize_text


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


def _collect_thread_facts(messages: list[dict[str, str]]) -> dict[str, str]:
    """Trích fact chỉ từ các tin nhắn user trong đúng một thread (không đọc đĩa)."""

    facts: dict[str, str] = {}
    for msg in messages:
        if msg.get("role") != "user":
            continue
        updates = extract_profile_updates(str(msg.get("content", "")))
        facts.update(updates)
    return facts


def _requested_fields(question: str) -> list[str]:
    lower = normalize_text(question).casefold()
    requested: list[str] = []
    field_triggers = (
        ("name", r"\b(?:tên|là ai|biết .* không|tóm tắt ngắn về mình)\b"),
        ("location", r"\b(?:ở đâu|nơi ở|đang sống|còn ở|sống ở)\b"),
        ("profession", r"\b(?:nghề|công việc|làm nghề)\b"),
        ("response_style", r"\b(?:style|kiểu trả lời|cách trả lời|phong cách)\b"),
        ("interests", r"\b(?:mối quan tâm|quan tâm|kỹ thuật)\b"),
        ("favorite_drink", r"\b(?:đồ uống|thức uống|uống gì)\b"),
        ("favorite_food", r"\b(?:món ăn|ăn gì)\b"),
        ("pet", r"\b(?:nuôi con gì|thú cưng|nuôi gì)\b"),
    )
    for key, pattern in field_triggers:
        if re.search(pattern, lower):
            requested.append(key)
    return requested


class BaselineAgent:
    """Agent A (Baseline): chỉ có within-session memory theo từng thread, không lưu User.md."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}

        # (Tuỳ chọn, bonus) bật live mode khi config cho phép.
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Trả về dict gồm `response` và thông tin token của lượt hiện tại."""

        # user_id không được dùng để nối lịch sử qua thread mới ở Baseline.
        _ = user_id
        return self._reply_offline(thread_id=thread_id, message=message)

    def token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.token_usage if session else 0

    def prompt_token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.prompt_tokens_processed if session else 0

    def compaction_count(self, thread_id: str) -> int:
        # Baseline has no compact memory.
        return 0

    def memory_file_size(self, user_id: str) -> int:
        # Baseline has no persistent memory file, so memory growth is always 0.
        return 0

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        """Hồi đáp xác định chỉ dựa vào lịch sử của đúng `thread_id`."""

        session = self.sessions.setdefault(thread_id, SessionState())
        session.messages.append({"role": "user", "content": message})

        # Baseline luôn đưa toàn bộ lịch sử thread + tin nhắn hiện tại vào prompt.
        prompt_tokens = sum(estimate_tokens(m["content"]) for m in session.messages)
        session.prompt_tokens_processed += prompt_tokens

        response_text = self._generate_offline_reply(session.messages, message)
        session.messages.append({"role": "assistant", "content": response_text})

        turn_tokens = estimate_tokens(message) + estimate_tokens(response_text)
        session.token_usage += turn_tokens

        return {
            "response": response_text,
            "prompt_tokens": prompt_tokens,
            "mode": "offline",
        }

    def _generate_offline_reply(self, thread_messages: list[dict[str, str]], message: str) -> str:
        lower = normalize_text(message).casefold()
        asked_fields = _requested_fields(message)
        is_recall_query = bool(asked_fields) and (
            "?" in message
            or any(
                cue in lower
                for cue in (
                    "nhắc lại",
                    "là gì",
                    "ở đâu",
                    "tên gì",
                    "nghề gì",
                    "con gì",
                    "như thế nào",
                    "tóm tắt",
                    "đâu mới là",
                    "nhớ lại",
                )
            )
        )

        if is_recall_query:
            thread_facts = _collect_thread_facts(thread_messages)
            parts = [
                f"{PROFILE_FIELDS[key]}: {thread_facts[key]}"
                for key in asked_fields
                if key in thread_facts
            ]
            if parts:
                return "Trong phiên này mình nhớ: " + "; ".join(parts) + "."
            return "Mình không có thông tin này trong phiên hội thoại hiện tại."

        return "Mình đã ghi nhận trong phiên hiện tại."

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — bỏ qua được nếu chỉ làm offline."""

        raise NotImplementedError
