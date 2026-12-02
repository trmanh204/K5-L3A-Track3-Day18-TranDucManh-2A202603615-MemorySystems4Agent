from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any, Iterable
import unicodedata

from vi_text import find_known_locations, normalize_text, split_sentences

# Schema gợi ý (CHO SẴN): các field mà câu hỏi recall trong `lab/raw-data/` cần tới.
# Không bắt buộc lưu đúng dạng key-value này (lưu câu khẳng định nguyên văn rồi truy xuất
# theo từ khoá cũng được); tách fact thành field có cấu trúc là hướng bonus "Entity extraction".
PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}

_FIELD_ORDER = tuple(PROFILE_FIELDS.keys())
_PROFILE_LINE_RE = re.compile(r"^- \*\*[^*]+\*\*\s*\(`([a-z_]+)`\):\s*(.+)$")

_QUESTION_PATTERNS = (
    re.compile(r"\b(?:phải không|đúng không|đâu mới là)\b", re.IGNORECASE),
    re.compile(
        r"\b(?:mình|tôi|em|anh|chị|bạn)\s+(?:tên|ở|làm nghề|nuôi)\s+(?:gì|đâu|con gì|như thế nào)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b(?:là gì|như thế nào|nuôi con gì|đang ở đâu|làm nghề gì)\b", re.IGNORECASE),
    re.compile(r"\b(?:có biết|có sống|có ở|có thể nhắc lại|thử nhớ lại xem)\b.*\b(?:không|là gì)\b", re.IGNORECASE),
    re.compile(
        r"\b(?:nhắc lại giúp mình|nhắc lại style|hãy nhắc ngắn gọn|tóm tắt ngắn về mình|bạn thử nhớ lại)\b",
        re.IGNORECASE,
    ),
)

_LOCATION_NOISE_RE = re.compile(
    r"\b(?:chỉ là nơi|đi họp|bay ra họp|đi công tác|công tác|du lịch|ghé chơi|"
    r"không phải nơi ở|không sống ở|đừng lấy|ví dụ cũ)\b",
    re.IGNORECASE,
)

_PROFESSION_NOISE_RE = re.compile(
    r"\b(?:câu đùa|đùa với|hay là chuyển sang|không còn làm|đừng nói|thông tin cũ|nghề cũ)\b",
    re.IGNORECASE,
)

# Bonus B1: dấu hiệu câu suy đoán / dự định chưa chắc chắn -> confidence thấp.
_LOW_CONFIDENCE_RE = re.compile(
    r"\b(?:có lẽ|hình như|chắc là|chắc sắp|đang cân nhắc|đang tính|dự định|"
    r"nghe nói|không chắc|biết đâu|có thể sẽ|có thể mình sẽ|tương lai có thể|"
    r"maybe|probably|might|thinking of)\b",
    re.IGNORECASE,
)

_HIGH_CONFIDENCE_RE = re.compile(
    r"\b(?:đính chính|không còn|chuyển sang|hiện tại|chắc chắn|nhắc lại lần cuối)\b",
    re.IGNORECASE,
)

_NAME_STOP_WORDS = {
    "và",
    "hiện",
    "đang",
    "ở",
    "tại",
    "làm",
    "thích",
    "nghề",
    "nơi",
    "muốn",
    "có",
    "là",
    "mình",
    "tôi",
    "không",
    "còn",
    "vẫn",
    "nhé",
    "nha",
    "ạ",
    "rồi",
    "trong",
    "khi",
    "cho",
}

_PROFESSION_NON_VALUES = {
    "việc",
    "việc từ xa",
    "sạch",
    "bài",
    "gì",
    "đúng",
    "sai",
    "quen",
    "tốt",
    "hết",
    "xong",
    "thêm",
    "lại",
    "ra",
    "theo",
    "chuyện",
}


def _norm_lower(text: str) -> str:
    return normalize_text(text).casefold()


def _is_question(sentence: str) -> bool:
    cleaned = normalize_text(sentence)
    if not cleaned:
        return True
    if cleaned.endswith("?"):
        return True
    lower = cleaned.casefold()
    # Câu hỏi / yêu cầu recall không có dấu hỏi ở cuối
    if any(p.search(lower) for p in _QUESTION_PATTERNS):
        return True
    return False


def estimate_tokens(text: str) -> int:
    """Ước lượng số token ổn định từ độ dài văn bản sau khi chuẩn hóa.

    - Chuỗi rỗng hoặc chỉ có khoảng trắng trả về 0.
    - Chuỗi có nội dung trả về số nguyên dương xấp xỉ len(text) / 4.
    """

    cleaned = normalize_text(text or "")
    if not cleaned:
        return 0
    return max(1, math.ceil(len(cleaned) / 4))


@dataclass
class UserProfileStore:
    """Persistent storage for `User.md` separated per user."""

    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        if not isinstance(user_id, str):
            raise ValueError("user_id must be a string")
        raw = unicodedata.normalize("NFC", user_id).strip()
        if not raw:
            raise ValueError("user_id must not be empty")
        if any(bad in raw for bad in ("/", "\\", ":", "\x00")) or ".." in raw:
            raise ValueError(f"Unsafe user_id: {user_id!r}")

        if re.fullmatch(r"[a-z0-9_-]+", raw):
            folder = raw
        else:
            slug = re.sub(r"[^a-z0-9_-]+", "_", raw.casefold()).strip("_") or "user"
            digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:8]
            folder = f"{slug}_{digest}"

        root_resolved = self.root_dir.resolve()
        candidate = (self.root_dir / folder / "User.md").resolve()
        if not candidate.is_relative_to(root_resolved):
            raise ValueError(f"Profile path escapes root_dir for user_id={user_id!r}")
        return self.root_dir / folder / "User.md"

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        if not path.exists():
            return ""
        return path.read_text(encoding="utf-8")

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        if not search_text:
            return False
        current = self.read_text(user_id)
        if search_text not in current:
            return False
        updated = current.replace(search_text, replacement, 1)
        self.write_text(user_id, updated)
        return True

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        if not path.exists():
            return 0
        return path.stat().st_size

    def facts(self, user_id: str) -> dict[str, str]:
        """Đọc các fact có cấu trúc từ `User.md` của user."""

        text = self.read_text(user_id)
        parsed: dict[str, str] = {}
        for line in text.splitlines():
            match = _PROFILE_LINE_RE.match(line.strip())
            if match:
                key, value = match.group(1), normalize_text(match.group(2))
                if key in PROFILE_FIELDS and value:
                    parsed[key] = value
        return parsed

    def upsert_facts(self, user_id: str, updates: dict[str, str]) -> Path | None:
        """Cập nhật hoặc ghi mới các fact vào `User.md` và trả về đường dẫn file."""

        clean_updates = {
            key: normalize_text(value)
            for key, value in updates.items()
            if key in PROFILE_FIELDS and normalize_text(value)
        }
        if not clean_updates:
            return None

        existing = self.facts(user_id)
        merged = dict(existing)
        for key, new_val in clean_updates.items():
            if key in {"interests", "response_style"} and key in merged:
                merged[key] = _merge_comma_items(merged[key], new_val)
            else:
                merged[key] = new_val

        lines = [f"# User Profile: {normalize_text(user_id)}", ""]
        for key in _FIELD_ORDER:
            if key in merged:
                lines.append(f"- **{PROFILE_FIELDS[key]}** (`{key}`): {merged[key]}")
        content = "\n".join(lines) + "\n"
        return self.write_text(user_id, content)

    # ------------------------------------------------------------------
    # Bonus B2: Controlled memory decay (xác định theo step/tần suất)
    # ------------------------------------------------------------------

    def _meta_path_for(self, user_id: str) -> Path:
        return self.path_for(user_id).parent / "memory_meta.json"

    def read_metadata(self, user_id: str) -> dict[str, dict[str, int]]:
        path = self._meta_path_for(user_id)
        if not path.exists():
            return {}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except (OSError, json.JSONDecodeError):
            pass
        return {}

    def write_metadata(self, user_id: str, metadata: dict[str, dict[str, int]]) -> Path:
        path = self._meta_path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
        return path

    def record_fact_touch(self, user_id: str, keys: Iterable[str], step: int) -> None:
        valid_keys = [k for k in keys if k in PROFILE_FIELDS]
        if not valid_keys:
            return
        meta = self.read_metadata(user_id)
        for key in valid_keys:
            entry = meta.get(key, {"last_step": step, "access_count": 0})
            entry["last_step"] = max(int(entry.get("last_step", 0)), int(step))
            entry["access_count"] = int(entry.get("access_count", 0)) + 1
            meta[key] = entry
        self.write_metadata(user_id, meta)

    def apply_decay(
        self,
        user_id: str,
        current_step: int,
        half_life: float = 10.0,
        min_strength: float = 0.35,
        protected_fields: tuple[str, ...] = ("name",),
    ) -> dict[str, Any]:
        """Suy giảm bộ nhớ có kiểm soát dựa trên tuổi (current_step - last_step) và tần suất nhắc lại."""

        if half_life <= 0:
            raise ValueError("half_life must be positive")
        existing = self.facts(user_id)
        meta = self.read_metadata(user_id)
        bytes_before = self.file_size(user_id)

        kept: dict[str, str] = {}
        decayed: list[str] = []
        scores: dict[str, float] = {}

        for key, value in existing.items():
            entry = meta.get(key, {"last_step": 0, "access_count": 1})
            last_step = int(entry.get("last_step", 0))
            access_count = int(entry.get("access_count", 1))
            strength = compute_decay_strength(
                last_step=last_step,
                access_count=access_count,
                current_step=current_step,
                half_life=half_life,
            )
            scores[key] = round(strength, 4)
            if key not in protected_fields and strength < min_strength:
                decayed.append(key)
            else:
                kept[key] = value

        if decayed:
            lines = [f"# User Profile: {normalize_text(user_id)}", ""]
            for key in _FIELD_ORDER:
                if key in kept:
                    lines.append(f"- **{PROFILE_FIELDS[key]}** (`{key}`): {kept[key]}")
            self.write_text(user_id, "\n".join(lines).rstrip() + "\n")
            new_meta = {k: v for k, v in meta.items() if k in kept}
            self.write_metadata(user_id, new_meta)

        bytes_after = self.file_size(user_id)
        return {
            "kept": list(kept.keys()),
            "decayed": decayed,
            "scores": scores,
            "bytes_before": bytes_before,
            "bytes_after": bytes_after,
        }


def compute_decay_strength(
    last_step: int,
    access_count: int,
    current_step: int,
    half_life: float = 10.0,
) -> float:
    """Tính độ bền bộ nhớ theo hàm mũ có tăng cường tần suất: min(1, R * 0.5^(age / half_life))."""

    age = max(0, int(current_step) - int(last_step))
    reinforcement = min(1.35, 1.0 + 0.1 * max(0, int(access_count) - 1))
    return min(1.0, reinforcement * (0.5 ** (age / half_life)))


def _merge_comma_items(existing: str, incoming: str) -> str:
    items: list[str] = []
    seen: set[str] = set()
    for chunk in (existing, incoming):
        for raw_part in re.split(r"[,;]+", chunk):
            part = normalize_text(raw_part)
            if not part:
                continue
            folded = part.casefold()
            if folded in seen:
                continue
            # Tránh giữ bản con ngắn hơn nếu đã có bản chi tiết hơn (vd: "bullet" vs "3 bullet ngắn")
            replaced = False
            for idx, prev in enumerate(items):
                prev_fold = prev.casefold()
                if prev_fold in folded:
                    items[idx] = part
                    seen.discard(prev_fold)
                    seen.add(folded)
                    replaced = True
                    break
                if folded in prev_fold:
                    replaced = True
                    break
            if not replaced:
                items.append(part)
                seen.add(folded)
    return ", ".join(items)


def _extract_name(sentence: str) -> str | None:
    patterns = (
        re.compile(
            r"(?:mình|tôi|em|anh|chị)\s+tên\s+(?:là\s+)?([^\n,.!?;:]+)",
            re.IGNORECASE,
        ),
        re.compile(
            r"\btên\s+(?:mình|tôi|của mình)\s+là\s+([^\n,.!?;:]+)",
            re.IGNORECASE,
        ),
        re.compile(
            r"(?:^|[:;,]\s*)tên\s+(?:là\s+)?([A-ZÀ-Ỹ][^\n,.!?;:]+)",
        ),
    )
    for pattern in patterns:
        match = pattern.search(sentence)
        if not match:
            continue
        raw_tail = normalize_text(match.group(1))
        tokens: list[str] = []
        for token in raw_tail.split():
            cleaned_tok = token.strip(".,;:!?\"'()")
            if not cleaned_tok:
                break
            if cleaned_tok.casefold() in _NAME_STOP_WORDS:
                break
            if not cleaned_tok[0].isupper() and tokens:
                break
            if not re.fullmatch(r"[A-Za-zÀ-ỹ0-9_-]+", cleaned_tok):
                break
            tokens.append(cleaned_tok)
            if len(tokens) >= 4:
                break
        if tokens:
            return " ".join(tokens)
    return None


def _extract_location(sentence: str) -> str | None:
    cleaned = normalize_text(sentence)
    lower = cleaned.casefold()

    # Loại toàn câu nếu là câu phủ định/ví dụ cũ/nhiễu đi họp không có vế đính chính
    if re.search(r"\b(?:đừng lấy|ví dụ cũ)\b", lower):
        return None

    locations = find_known_locations(cleaned)

    # 1. Mẫu chuyển đổi rõ ràng: "từ <A> sang <B>"
    transition_match = re.search(
        r"\btừ\s+([^,.;!?]+?)\s+(?:chuyển\s+)?(?:sang|đến|tới|qua)\s+([^,.;!?]+)",
        cleaned,
        re.IGNORECASE,
    )
    if transition_match:
        target_locs = find_known_locations(transition_match.group(2))
        if target_locs:
            return target_locs[0][0]

    # 2. Tách theo vế câu để bỏ vế phủ định / nhiễu / thông tin cũ
    clauses = [
        normalize_text(c)
        for c in re.split(r"(?:[,;:]|\b(?:nhưng|chứ|dù|còn)\b)", cleaned, flags=re.IGNORECASE)
        if normalize_text(c)
    ]

    residence_cue = re.compile(
        r"\b(?:đang sống ở|sống ở|đang ở|hiện ở|hiện đang ở|chuyển sang sống ở|"
        r"chuyển sang ở|chuyển về|chuyển đến|chuyển tới|vẫn ở|"
        r"nơi ở hiện tại\s*(?:là)?|đang làm việc ở|mình ở|tôi ở|em ở|anh ở|chị ở)\b",
        re.IGNORECASE,
    )
    clause_negation = re.compile(
        r"\b(?:không còn|không sống|không phải|trước đó|lúc đầu|chỉ là nơi|"
        r"đi họp|bay ra họp|công tác|du lịch|ví dụ cũ|đừng lấy)\b",
        re.IGNORECASE,
    )

    candidate: str | None = None
    for clause in clauses:
        if clause_negation.search(clause):
            continue
        clause_locs = find_known_locations(clause)
        if clause_locs and residence_cue.search(clause):
            candidate = clause_locs[-1][0]
            continue
        # Fallback cho địa danh ngoài KNOWN_LOCATIONS nếu có tín hiệu nơi ở rõ ràng
        if not clause_locs:
            unknown_match = re.search(
                r"\b(?:đang sống ở|sống ở|chuyển sang sống ở|chuyển sang ở|nơi ở hiện tại\s+là)\s+"
                r"([A-ZÀ-Ỹ][\wÀ-ỹ]*(?:\s+[A-ZÀ-Ỹ][\wÀ-ỹ]*){0,3})",
                clause,
            )
            if unknown_match:
                candidate = normalize_text(unknown_match.group(1))

    if candidate:
        return candidate

    # 3. Trường hợp cả câu có 1 địa danh hợp lệ và không chứa dấu hiệu nhiễu
    if len(locations) == 1 and not _LOCATION_NOISE_RE.search(lower) and residence_cue.search(cleaned):
        return locations[0][0]

    return None


def _clean_profession(raw: str) -> str | None:
    text = normalize_text(raw)
    text = re.split(
        r"\b(?:cho|tại|ở|với|chứ|không|nữa|và|để|vì|trong|này|khi|nên|nhưng|còn)\b",
        text,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0]
    text = text.strip(" .,;:!?\"'()-")
    if not text:
        return None
    lower = text.casefold()
    if lower in _PROFESSION_NON_VALUES or lower.startswith("việc "):
        return None
    if len(text.split()) > 5 or len(text) < 2:
        return None
    return text


def _extract_profession(sentence: str) -> str | None:
    cleaned = normalize_text(sentence)
    lower = cleaned.casefold()

    if re.search(r"\b(?:đừng nói|thông tin cũ)\b", lower):
        return None

    clauses = [
        normalize_text(c)
        for c in re.split(r"(?:[,;:]|\b(?:nhưng|chứ)\b)", cleaned, flags=re.IGNORECASE)
        if normalize_text(c)
    ]

    patterns = (
        re.compile(r"\b(?:giờ\s+)?(?:chuyển sang|đổi sang)\s+(?:làm\s+)?([A-Za-zÀ-ỹ][A-Za-z0-9À-ỹ /+-]{1,45})", re.IGNORECASE),
        re.compile(
            r"\b(?:nghề nghiệp hiện tại|nghề hiện tại|nghề nghiệp|nghề của mình)\s*(?:thì\s+)?(?:vẫn\s+)?(?:là)\s+([A-Za-zÀ-ỹ][A-Za-z0-9À-ỹ /+-]{1,45})",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(?:mình|tôi|em|anh|chị)\s+(?:hiện\s+)?(?:đang\s+|vẫn\s+)?làm\s+([A-Za-zÀ-ỹ][A-Za-z0-9À-ỹ /+-]{1,45})",
            re.IGNORECASE,
        ),
        re.compile(
            r"\bvà\s+(?:hiện\s+)?(?:đang\s+|vẫn\s+)?làm\s+([A-Za-zÀ-ỹ][A-Za-z0-9À-ỹ /+-]{1,45})",
            re.IGNORECASE,
        ),
        re.compile(
            r"(?:^|\b)nghề\s+(?!nghiệp\b|hiện\b|cũ\b|mới\b|của\b|gì\b)([A-Za-zÀ-ỹ][A-Za-z0-9À-ỹ /+-]{1,45})$",
            re.IGNORECASE,
        ),
    )

    found: str | None = None
    for clause in clauses:
        if _PROFESSION_NOISE_RE.search(clause):
            continue
        for pattern in patterns:
            match = pattern.search(clause)
            if not match:
                continue
            prof = _clean_profession(match.group(1))
            if prof:
                found = prof
                break
    return found


def _extract_response_style(sentence: str) -> str | None:
    cleaned = normalize_text(sentence)
    lower = cleaned.casefold()
    if not re.search(r"\b(?:trả lời|giải thích|trình bày|câu trả lời|style)\b", lower):
        return None
    # Bỏ qua câu chỉ nhắc chung chung về khái niệm style mà không nêu tiêu chí cụ thể
    if not re.search(r"\b(?:muốn|thích|ưu tiên|hãy|nên|vẫn giữ|giữ nguyên|nhắc lại lần cuối|dài hạn)\b", lower):
        return None

    traits: list[str] = []
    checks = (
        (r"\bngắn gọn\b|\bngắn\b|\bgọn\b", "ngắn gọn"),
        (r"\brõ ý\b", "rõ ý"),
        (r"\b3\s*bullet\b", "3 bullet ngắn"),
        (r"\bbullet\b", "có bullet ngắn"),
        (r"\bví dụ thực chiến\b", "có ví dụ thực chiến"),
        (r"\bví dụ thực tế\b", "có ví dụ thực tế"),
        (r"\btrade-off\b", "nhấn trade-off"),
        (r"\bcó cấu trúc\b", "có cấu trúc"),
        (r"\bđịnh lượng\b|\bsố liệu\b", "có số liệu minh họa"),
    )
    for pattern, label in checks:
        if re.search(pattern, lower):
            # Tránh vừa thêm "3 bullet ngắn" vừa thêm "có bullet ngắn"
            if label == "có bullet ngắn" and "3 bullet ngắn" in traits:
                continue
            traits.append(label)

    if traits:
        return ", ".join(traits)
    return None


def _extract_interests(sentence: str) -> str | None:
    cleaned = normalize_text(sentence)

    # Bỏ qua mệnh đề quan hệ như "style trả lời mình thích" / "đồ uống yêu thích của mình"
    if re.search(r"\b(?:style|kiểu trả lời|đồ uống|món ăn|nơi ở)\b[^.,;]*\bmình thích\b", cleaned, re.IGNORECASE):
        return None

    match = re.search(
        r"\b(?:mình|tôi|em|anh|chị)\s+(?:vẫn\s+)?(?:đang\s+)?(?:thích|quan tâm(?:\s+nhiều)?\s+(?:đến|tới))\s+([^.!?]+)",
        cleaned,
        re.IGNORECASE,
    )
    if not match:
        return None

    tail = normalize_text(match.group(1))
    # Bỏ qua nếu là câu về style trả lời, đồ ăn/uống đơn lẻ, so sánh hoặc cụm giới từ
    if re.match(
        r"^(?:cách|kiểu|ăn|uống|câu trả lời|style|tin này|markdown|so sánh|trong|hơn|để|khi|như|vì)\b",
        tail.casefold(),
    ):
        return None

    raw_items = re.split(r"\s*(?:,|;|\bvà\b)\s*", tail, flags=re.IGNORECASE)
    tech_items: list[str] = []
    for item in raw_items:
        part = normalize_text(item).strip(" .,;:")
        part_low = part.casefold()
        if not part or len(part.split()) > 5:
            continue
        if any(
            skip in part_low
            for skip in (
                "cà phê",
                "trà",
                "đồ uống",
                "món ăn",
                "cách giải thích",
                "cách trình bày",
                "bullet",
                "ngắn gọn",
                "chạy bộ",
                "lo-fi",
                "nghe nhạc",
                "stress test",
            )
        ):
            continue
        tech_items.append(part)

    if tech_items:
        return ", ".join(tech_items)
    return None


def _extract_favorite_drink(sentence: str) -> str | None:
    cleaned = normalize_text(sentence)
    patterns = (
        re.compile(r"\bđồ uống yêu thích(?:\s+của\s+mình)?\s+(?:là|:)\s*([^.!?,;]+)", re.IGNORECASE),
        re.compile(
            r"\b(?:mình|tôi|em|anh|chị)\s+(?:vẫn\s+)?(?:thích uống|hay uống|uống)\s+"
            r"((?:cà phê|trà|matcha|nước|sữa|espresso|latte|americano|cold brew)[^.!?,;]*)",
            re.IGNORECASE,
        ),
    )
    for pattern in patterns:
        match = pattern.search(cleaned)
        if not match:
            continue
        val = normalize_text(match.group(1))
        val = re.split(r"\b(?:như cũ|nhưng|mỗi ngày|vào buổi|để|cho)\b", val, maxsplit=1, flags=re.IGNORECASE)[0]
        val = val.strip(" .,;:")
        if val and val.casefold() not in {"gì", "con gì", "nào", "không"}:
            return val
    return None


def _extract_favorite_food(sentence: str) -> str | None:
    cleaned = normalize_text(sentence)
    patterns = (
        re.compile(r"\bmón ăn yêu thích(?:\s+của\s+mình)?\s+(?:là|:)\s*([^.!?,;]+)", re.IGNORECASE),
        re.compile(r"\b(?:mình|tôi|em|anh|chị)\s+(?:rất\s+)?thích ăn\s+([^.!?,;]+)", re.IGNORECASE),
        re.compile(r"\băn\s+([^.!?,;]+?)\s+và\s+thấy\s+đúng\s+là\s+món\s+ruột", re.IGNORECASE),
    )
    for pattern in patterns:
        match = pattern.search(cleaned)
        if not match:
            continue
        val = normalize_text(match.group(1)).strip(" .,;:")
        if val:
            return val
    return None


def _extract_pet(sentence: str) -> str | None:
    cleaned = normalize_text(sentence)
    patterns = (
        re.compile(
            r"\b(?:mình|tôi|em|anh|chị)\s+(?:có\s+)?nuôi\s+(?:một\s+)?(?:bé\s+|con\s+|chú\s+)?([^.!?,;]+)",
            re.IGNORECASE,
        ),
        re.compile(r"\bthú cưng(?:\s+của\s+mình)?\s+(?:là|:)\s*([^.!?,;]+)", re.IGNORECASE),
    )
    for pattern in patterns:
        match = pattern.search(cleaned)
        if not match:
            continue
        val = normalize_text(match.group(1))
        val = re.split(r"\b(?:vì|nên|rất|dạo này)\b", val, maxsplit=1, flags=re.IGNORECASE)[0]
        val = val.strip(" .,;:")
        if val and val.casefold() not in {"gì", "con gì", "nào", "không"}:
            return val
    return None


def _sentence_confidence(sentence: str) -> float:
    """Ước lượng độ tin cậy của một câu khẳng định cho Bonus B1 (confidence threshold)."""

    if _LOW_CONFIDENCE_RE.search(sentence):
        return 0.45
    if _HIGH_CONFIDENCE_RE.search(sentence):
        return 0.95
    return 0.90


def extract_profile_updates_with_confidence(message: str) -> dict[str, tuple[str, float]]:
    """Trích các fact ổn định kèm điểm tin cậy trong [0.0, 1.0] (hỗ trợ Bonus B1)."""

    scored: dict[str, tuple[str, float]] = {}
    for sentence in split_sentences(message):
        if _is_question(sentence):
            continue

        confidence = _sentence_confidence(sentence)
        extractors = (
            ("name", _extract_name),
            ("location", _extract_location),
            ("profession", _extract_profession),
            ("response_style", _extract_response_style),
            ("interests", _extract_interests),
            ("favorite_drink", _extract_favorite_drink),
            ("favorite_food", _extract_favorite_food),
            ("pet", _extract_pet),
        )
        for field_name, fn in extractors:
            value = fn(sentence)
            if not value:
                continue
            if field_name in {"interests", "response_style"} and field_name in scored:
                prev_val, prev_conf = scored[field_name]
                scored[field_name] = (_merge_comma_items(prev_val, value), max(prev_conf, confidence))
            else:
                scored[field_name] = (value, confidence)

    return scored


def extract_profile_updates(message: str, min_confidence: float = 0.0) -> dict[str, str]:
    """Trích các fact ổn định của người dùng từ văn bản hội thoại.

    - Bỏ qua câu hỏi.
    - Xử lý đính chính (lấy giá trị mới nhất trong câu/lượt) và lọc nhiễu (đi họp, câu đùa).
    - Trả về dict[str, str] chỉ chứa các field xuất hiện chắc chắn và đạt `min_confidence`.
    """

    scored = extract_profile_updates_with_confidence(message)
    return {
        field_name: value
        for field_name, (value, confidence) in scored.items()
        if confidence >= min_confidence
    }


def _shorten_snippet(text: str, max_chars: int = 96) -> str:
    cleaned = normalize_text(text)
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max_chars - 3].rstrip() + "..."


def _parse_summary_facts(summary: str) -> dict[str, str]:
    facts: dict[str, str] = {}
    for line in summary.splitlines():
        stripped = line.strip()
        if stripped.startswith("- ") and ":" in stripped:
            label_part, val_part = stripped[2:].split(":", 1)
            label_clean = normalize_text(label_part)
            val_clean = normalize_text(val_part)
            for key, label in PROFILE_FIELDS.items():
                if label_clean == label and val_clean:
                    facts[key] = val_clean
    return facts


def _parse_summary_notes(summary: str) -> list[str]:
    notes: list[str] = []
    in_notes = False
    for line in summary.splitlines():
        stripped = line.strip()
        if stripped.startswith("Tóm tắt lịch sử:"):
            in_notes = True
            continue
        if stripped.startswith("Thông tin ổn định:"):
            in_notes = False
            continue
        if in_notes and stripped.startswith("- "):
            note = normalize_text(stripped[2:])
            if note:
                notes.append(note)
    return notes


def summarize_messages(
    messages: list[dict[str, str]],
    max_items: int = 6,
    previous_summary: str = "",
) -> str:
    """Tạo bản tóm tắt gọn cho phần lịch sử cũ, có kế thừa summary trước đó.

    - Giữ lại các fact ổn định đã trích xuất xuyên suốt nhiều lần nén.
    - Giới hạn số mục ghi chú và độ dài mỗi mục để summary luôn gọn hơn lịch sử gốc.
    """

    facts = _parse_summary_facts(previous_summary) if previous_summary else {}
    notes = _parse_summary_notes(previous_summary) if previous_summary else []
    seen_notes = {n.casefold() for n in notes}

    for msg in messages:
        role = str(msg.get("role", "user"))
        content = normalize_text(str(msg.get("content", "")))
        if not content:
            continue
        if role == "user":
            extracted = extract_profile_updates(content)
            for key, val in extracted.items():
                if key in {"interests", "response_style"} and key in facts:
                    facts[key] = _merge_comma_items(facts[key], val)
                else:
                    facts[key] = val

            first_sentence = split_sentences(content)[0] if split_sentences(content) else content
            snippet = _shorten_snippet(first_sentence, max_chars=96)
            folded = snippet.casefold()
            if folded not in seen_notes:
                notes.append(snippet)
                seen_notes.add(folded)

    if len(notes) > max_items:
        # Giữ lại mục mở đầu và các mục gần nhất trong giới hạn max_items
        if max_items <= 1:
            notes = notes[-1:]
        else:
            notes = [notes[0], *notes[-(max_items - 1) :]]

    sections: list[str] = []
    if facts:
        fact_lines = ["Thông tin ổn định:"]
        for key in _FIELD_ORDER:
            if key in facts:
                fact_lines.append(f"- {PROFILE_FIELDS[key]}: {facts[key]}")
        sections.append("\n".join(fact_lines))

    if notes:
        note_lines = ["Tóm tắt lịch sử:"]
        for item in notes:
            note_lines.append(f"- {item}")
        sections.append("\n".join(note_lines))

    return "\n".join(sections).strip()


@dataclass
class CompactMemoryManager:
    """Quản lý bộ nhớ nén theo từng thread cho các hội thoại dài."""

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def _ensure_thread(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            self.state[thread_id] = {
                "messages": [],
                "summary": "",
                "compactions": 0,
            }
        return self.state[thread_id]

    def _thread_context_tokens(self, thread_state: dict[str, object]) -> int:
        summary = str(thread_state["summary"])
        messages = thread_state["messages"]
        assert isinstance(messages, list)
        total = estimate_tokens(summary)
        for msg in messages:
            total += estimate_tokens(str(msg.get("content", "")))
        return total

    def append(self, thread_id: str, role: str, content: str) -> None:
        thread_state = self._ensure_thread(thread_id)
        messages = thread_state["messages"]
        assert isinstance(messages, list)
        messages.append({"role": role, "content": content})

        if len(messages) > self.keep_messages and self._thread_context_tokens(thread_state) > self.threshold_tokens:
            if self.keep_messages > 0:
                older = messages[: -self.keep_messages]
                recent = messages[-self.keep_messages :]
            else:
                older = list(messages)
                recent = []

            if older:
                prev_summary = str(thread_state["summary"])
                new_summary = summarize_messages(older, max_items=6, previous_summary=prev_summary)
                thread_state["summary"] = new_summary
                thread_state["messages"] = recent
                thread_state["compactions"] = int(thread_state["compactions"]) + 1

    def context(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            return {"messages": [], "summary": "", "compactions": 0}
        thread_state = self.state[thread_id]
        messages = thread_state["messages"]
        assert isinstance(messages, list)
        return {
            "messages": [dict(m) for m in messages],
            "summary": str(thread_state["summary"]),
            "compactions": int(thread_state["compactions"]),
        }

    def compaction_count(self, thread_id: str) -> int:
        if thread_id not in self.state:
            return 0
        return int(self.state[thread_id]["compactions"])
