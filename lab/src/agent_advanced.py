from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    PROFILE_FIELDS,
    CompactMemoryManager,
    UserProfileStore,
    estimate_tokens,
    extract_profile_updates,
)
from model_provider import build_chat_model
from vi_text import normalize_text


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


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


class AdvancedAgent:
    """Agent B (Advanced): kết hợp 3 lớp nhớ — recent messages, persistent `User.md`, compact summary."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        self._thread_to_scoped: dict[str, set[str]] = {}

        # (Tuỳ chọn, bonus) bật live mode khi config cho phép.
        self.langchain_agent = None

    def _scoped_thread_id(self, user_id: str, thread_id: str) -> str:
        scoped = f"{user_id}::{thread_id}"
        self._thread_to_scoped.setdefault(thread_id, set()).add(scoped)
        return scoped

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Điều phối giữa chế độ offline (bắt buộc) và live (tuỳ chọn bonus)."""

        return self._reply_offline(user_id=user_id, thread_id=thread_id, message=message)

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        scoped_keys = self._thread_to_scoped.get(thread_id)
        if not scoped_keys:
            return self.compact_memory.compaction_count(thread_id)
        return sum(self.compact_memory.compaction_count(k) for k in scoped_keys)

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Luồng xử lý offline xác định:
        1. Trích fact ổn định từ tin nhắn mới.
        2. Lưu / cập nhật vào `User.md` của đúng `user_id`.
        3. Append tin nhắn user vào `CompactMemoryManager` theo thread đã tách theo user.
        4. Ước lượng prompt tokens từ `User.md` + `summary` + `recent messages` (message hiện tại tính đúng 1 lần).
        5. Sinh câu trả lời từ hồ sơ bền vững + ngữ cảnh thread.
        6. Append câu trả lời assistant và cập nhật 2 bộ đếm token.
        """

        updates = extract_profile_updates(message)
        if updates:
            self.profile_store.upsert_facts(user_id, updates)

        scoped_id = self._scoped_thread_id(user_id, thread_id)
        self.compact_memory.append(scoped_id, "user", message)

        prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)
        response_text = self._offline_response(user_id, thread_id, message)

        self.compact_memory.append(scoped_id, "assistant", response_text)

        turn_tokens = estimate_tokens(message) + estimate_tokens(response_text)
        self.thread_tokens[thread_id] = self.thread_tokens.get(thread_id, 0) + turn_tokens
        self.thread_prompt_tokens[thread_id] = self.thread_prompt_tokens.get(thread_id, 0) + prompt_tokens

        return {
            "response": response_text,
            "prompt_tokens": prompt_tokens,
            "mode": "offline",
        }

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        """Ước lượng tổng token prompt cho 1 lượt: User.md + summary + recent messages."""

        profile_text = self.profile_store.read_text(user_id)
        scoped_id = self._scoped_thread_id(user_id, thread_id)
        ctx = self.compact_memory.context(scoped_id)
        summary_text = str(ctx.get("summary", ""))
        recent_messages = ctx.get("messages", [])
        assert isinstance(recent_messages, list)

        total = estimate_tokens(profile_text) + estimate_tokens(summary_text)
        for msg in recent_messages:
            total += estimate_tokens(str(msg.get("content", "")))
        return total

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        """Sinh câu trả lời xác định dựa trên hồ sơ bền vững `User.md` và ngữ cảnh hiện tại."""

        facts = self.profile_store.facts(user_id)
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
                    "mô tả ngắn gọn mình là ai",
                )
            )
        )

        if is_recall_query:
            parts = [
                f"{PROFILE_FIELDS[key]}: {facts[key]}"
                for key in asked_fields
                if key in facts
            ]
            if parts:
                return "Theo hồ sơ đã lưu: " + "; ".join(parts) + "."
            return "Mình chưa có thông tin này trong hồ sơ của bạn."

        if "tóm tắt" in lower and facts:
            summary_keys = ("name", "location", "profession", "interests", "response_style")
            parts = [f"{PROFILE_FIELDS[k]}: {facts[k]}" for k in summary_keys if k in facts]
            if parts:
                return "Tóm tắt hồ sơ: " + "; ".join(parts) + "."

        return "Mình đã ghi nhận và cập nhật ngữ cảnh cho bạn."

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — bỏ qua được nếu chỉ làm offline."""

        raise NotImplementedError
