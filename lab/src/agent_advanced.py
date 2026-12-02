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
    extract_profile_updates_with_confidence,
)
from model_provider import (
    build_chat_model,
    input_tokens_from_usage,
    message_text,
)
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
        # Bonus B1 & B2 tracking
        self.filtered_facts_log: list[dict[str, Any]] = []
        self.user_steps: dict[str, int] = {}

        # Bonus B3: chỉ khởi tạo live model/agent khi không ép offline và config có live_mode=True.
        self.langchain_agent = None
        if not force_offline and self.config.live_mode:
            self.langchain_agent = self._maybe_build_langchain_agent()

    def _scoped_thread_id(self, user_id: str, thread_id: str) -> str:
        scoped = f"{user_id}::{thread_id}"
        self._thread_to_scoped.setdefault(thread_id, set()).add(scoped)
        return scoped

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Điều phối giữa chế độ offline (bắt buộc) và live (bonus B3)."""

        if self.langchain_agent is not None:
            return self._reply_live(user_id=user_id, thread_id=thread_id, message=message)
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

    def apply_memory_decay(
        self,
        user_id: str,
        current_step: int | None = None,
        half_life: float = 10.0,
        min_strength: float = 0.35,
        protected_fields: tuple[str, ...] = ("name",),
    ) -> dict[str, Any]:
        """Bonus B2: kích hoạt suy giảm bộ nhớ có kiểm soát cho `user_id` tại `current_step`."""

        step = self.user_steps.get(user_id, 0) if current_step is None else int(current_step)
        return self.profile_store.apply_decay(
            user_id=user_id,
            current_step=step,
            half_life=half_life,
            min_strength=min_strength,
            protected_fields=protected_fields,
        )

    def _extract_and_persist_profile(self, user_id: str, thread_id: str, message: str) -> int:
        """Trích fact có chấm điểm tin cậy (Bonus B1), lọc theo ngưỡng và ghi nhận step (Bonus B2)."""

        step = self.user_steps.get(user_id, 0) + 1
        self.user_steps[user_id] = step

        threshold = float(self.config.confidence_threshold)
        scored = extract_profile_updates_with_confidence(message)
        accepted: dict[str, str] = {}
        for field_name, (value, confidence) in scored.items():
            if confidence >= threshold:
                accepted[field_name] = value
            else:
                self.filtered_facts_log.append(
                    {
                        "user_id": user_id,
                        "thread_id": thread_id,
                        "field": field_name,
                        "value": value,
                        "confidence": confidence,
                        "threshold": threshold,
                    }
                )

        if accepted:
            self.profile_store.upsert_facts(user_id, accepted)
            self.profile_store.record_fact_touch(user_id, accepted.keys(), step=step)

        return step

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Luồng xử lý offline xác định:
        1. Trích fact ổn định kèm confidence (B1) và lưu vào `User.md` của đúng `user_id`.
        2. Append tin nhắn user vào `CompactMemoryManager` theo thread đã tách theo user.
        3. Ước lượng prompt tokens từ `User.md` + `summary` + `recent messages` (message hiện tại tính đúng 1 lần).
        4. Sinh câu trả lời từ hồ sơ bền vững + ngữ cảnh thread.
        5. Append câu trả lời assistant và cập nhật 2 bộ đếm token.
        """

        step = self._extract_and_persist_profile(user_id, thread_id, message)

        scoped_id = self._scoped_thread_id(user_id, thread_id)
        self.compact_memory.append(scoped_id, "user", message)

        prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)
        response_text = self._offline_response(user_id, thread_id, message, step=step)

        self.compact_memory.append(scoped_id, "assistant", response_text)

        turn_tokens = estimate_tokens(message) + estimate_tokens(response_text)
        self.thread_tokens[thread_id] = self.thread_tokens.get(thread_id, 0) + turn_tokens
        self.thread_prompt_tokens[thread_id] = self.thread_prompt_tokens.get(thread_id, 0) + prompt_tokens

        return {
            "response": response_text,
            "prompt_tokens": prompt_tokens,
            "mode": "offline",
        }

    def _reply_live(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Bonus B3: gọi LLM thật kết hợp `User.md` bền vững + `CompactMemoryManager`."""

        step = self._extract_and_persist_profile(user_id, thread_id, message)
        scoped_id = self._scoped_thread_id(user_id, thread_id)
        self.compact_memory.append(scoped_id, "user", message)

        profile_text = self.profile_store.read_text(user_id).strip()
        ctx = self.compact_memory.context(scoped_id)
        summary_text = str(ctx.get("summary", "")).strip()
        recent_messages = ctx.get("messages", [])
        assert isinstance(recent_messages, list)

        # Đánh dấu reinforcement cho các trường được hỏi (Bonus B2)
        asked_fields = _requested_fields(message)
        if asked_fields:
            existing_facts = self.profile_store.facts(user_id)
            recalled = [k for k in asked_fields if k in existing_facts]
            if recalled:
                self.profile_store.record_fact_touch(user_id, recalled, step=step)

        system_parts = [
            "Bạn là trợ lý AI tiếng Việt có bộ nhớ dài hạn. Trả lời ngắn gọn, chính xác, "
            "chỉ dùng thông tin hiện tại trong hồ sơ người dùng (User.md) và ngữ cảnh dưới đây. "
            "Nếu người dùng đã đính chính thông tin, tuyệt đối không nhắc lại thông tin cũ đã lỗi thời."
        ]
        if profile_text:
            system_parts.append(f"[Hồ sơ người dùng User.md]\n{profile_text}")
        if summary_text:
            system_parts.append(f"[Tóm tắt lịch sử đã nén]\n{summary_text}")

        lc_messages: list[tuple[str, str]] = [("system", "\n\n".join(system_parts))]
        for msg in recent_messages:
            role = "human" if msg.get("role") == "user" else "ai"
            lc_messages.append((role, str(msg.get("content", ""))))

        chat_model = self.langchain_agent["model"]
        ai_msg = chat_model.invoke(lc_messages)
        response_text = message_text(ai_msg).strip()

        provider_input_tokens = input_tokens_from_usage([ai_msg])
        fallback_prompt = self._estimate_prompt_context_tokens(user_id, thread_id)
        prompt_tokens = provider_input_tokens if provider_input_tokens is not None else fallback_prompt

        self.compact_memory.append(scoped_id, "assistant", response_text)

        turn_tokens = estimate_tokens(message) + estimate_tokens(response_text)
        self.thread_tokens[thread_id] = self.thread_tokens.get(thread_id, 0) + turn_tokens
        self.thread_prompt_tokens[thread_id] = self.thread_prompt_tokens.get(thread_id, 0) + prompt_tokens

        return {
            "response": response_text,
            "prompt_tokens": prompt_tokens,
            "provider_input_tokens": provider_input_tokens,
            "mode": "live",
            "provider": self.config.model.provider,
            "model": self.config.model.model_name,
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

    def _offline_response(
        self,
        user_id: str,
        thread_id: str,
        message: str,
        step: int | None = None,
    ) -> str:
        """Sinh câu trả lời xác định dựa trên hồ sơ bền vững `User.md` và ngữ cảnh hiện tại."""

        _ = thread_id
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
            recalled_keys = [key for key in asked_fields if key in facts]
            if recalled_keys:
                if step is not None:
                    self.profile_store.record_fact_touch(user_id, recalled_keys, step=step)
                parts = [f"{PROFILE_FIELDS[key]}: {facts[key]}" for key in recalled_keys]
                return "Theo hồ sơ đã lưu: " + "; ".join(parts) + "."
            return "Mình chưa có thông tin này trong hồ sơ của bạn."

        if "tóm tắt" in lower and facts:
            summary_keys = ("name", "location", "profession", "interests", "response_style")
            parts = [f"{PROFILE_FIELDS[k]}: {facts[k]}" for k in summary_keys if k in facts]
            if parts:
                return "Tóm tắt hồ sơ: " + "; ".join(parts) + "."

        return "Mình đã ghi nhận và cập nhật ngữ cảnh cho bạn."

    def _maybe_build_langchain_agent(self):
        """Bonus B3 (live mode): khởi tạo model LangChain + công cụ đọc/ghi `User.md` + `InMemorySaver`."""

        from langchain_core.tools import tool
        from langgraph.checkpoint.memory import InMemorySaver

        model = build_chat_model(self.config.model)
        store = self.profile_store

        @tool
        def read_user_profile(user_id: str) -> str:
            """Đọc toàn bộ nội dung `User.md` của một người dùng."""

            return store.read_text(user_id)

        @tool
        def update_user_profile(user_id: str, note: str) -> str:
            """Trích fact ổn định từ ghi chú và cập nhật vào `User.md`."""

            updates = extract_profile_updates(note, min_confidence=self.config.confidence_threshold)
            if updates:
                store.upsert_facts(user_id, updates)
                return f"Đã cập nhật {len(updates)} trường vào User.md."
            return "Không có fact ổn định nào đủ ngưỡng tin cậy."

        return {
            "model": model,
            "checkpointer": InMemorySaver(),
            "tools": [read_user_profile, update_user_profile],
        }
