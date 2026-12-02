from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any

from config import LabConfig, load_config
from memory_store import PROFILE_FIELDS, estimate_tokens, extract_profile_updates
from model_provider import (
    build_chat_model,
    input_tokens_from_usage,
    message_text,
    turn_messages,
)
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

        # Bonus B3: chỉ khởi tạo live agent khi không bị ép offline và config có live_mode=True.
        self.langchain_agent = None
        if not force_offline and self.config.live_mode:
            self.langchain_agent = self._maybe_build_langchain_agent()

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Trả về dict gồm `response` và thông tin token của lượt hiện tại."""

        # user_id không được dùng để nối lịch sử qua thread mới ở Baseline.
        _ = user_id
        if self.langchain_agent is not None:
            return self._reply_live(thread_id=thread_id, message=message)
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

    def _reply_live(self, thread_id: str, message: str) -> dict[str, Any]:
        """Bonus B3: gọi LLM thật qua LangGraph/LangChain chỉ với short-term memory theo thread."""

        session = self.sessions.setdefault(thread_id, SessionState())
        session.messages.append({"role": "user", "content": message})

        result = self.langchain_agent.invoke(
            {"messages": [{"role": "user", "content": message}]},
            config={"configurable": {"thread_id": thread_id}},
        )
        all_msgs = result.get("messages", []) if isinstance(result, dict) else []
        new_msgs = turn_messages(all_msgs)
        response_text = message_text(new_msgs[-1]) if new_msgs else ""

        provider_input_tokens = input_tokens_from_usage(new_msgs)
        fallback_prompt = sum(estimate_tokens(m["content"]) for m in session.messages)
        prompt_tokens = provider_input_tokens if provider_input_tokens is not None else fallback_prompt

        session.messages.append({"role": "assistant", "content": response_text})
        turn_tokens = estimate_tokens(message) + estimate_tokens(response_text)
        session.token_usage += turn_tokens
        session.prompt_tokens_processed += prompt_tokens

        return {
            "response": response_text,
            "prompt_tokens": prompt_tokens,
            "provider_input_tokens": provider_input_tokens,
            "mode": "live",
            "provider": self.config.model.provider,
            "model": self.config.model.model_name,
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
        """Bonus B3 (live mode): khởi tạo LangChain agent + InMemorySaver (import lazy)."""

        from langchain.agents import create_agent
        from langgraph.checkpoint.memory import InMemorySaver

        model = build_chat_model(self.config.model)
        checkpointer = InMemorySaver()
        system_prompt = (
            "Bạn là trợ lý tiếng Việt ngắn gọn. Chỉ trả lời dựa trên lịch sử của phiên hiện tại. "
            "Nếu người dùng hỏi thông tin cá nhân chưa từng được nhắc trong phiên này, hãy nói rõ là "
            "bạn chưa có thông tin đó trong phiên hiện tại, tuyệt đối không bịa."
        )
        return create_agent(
            model=model,
            tools=[],
            system_prompt=system_prompt,
            checkpointer=checkpointer,
        )
