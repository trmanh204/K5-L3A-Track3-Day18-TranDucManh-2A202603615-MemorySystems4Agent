from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import unicodedata

import pytest

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import CompactMemoryManager, UserProfileStore


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def make_config(tmp_path: Path):
    """Build an isolated offline LabConfig pointing to tmp_path with a low compact threshold."""

    base = load_config(tmp_path)
    state_dir = tmp_path / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    return replace(
        base,
        state_dir=state_dir,
        compact_threshold_tokens=80,
        compact_keep_messages=2,
        live_mode=False,
    )


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    """Verify `User.md` supports create, read, single-occurrence edit, isolation, and path safety."""

    store = UserProfileStore(tmp_path / "profiles")
    assert store.read_text("user_one") == ""
    assert store.file_size("user_one") == 0

    written_path = store.write_text("user_one", "Nơi ở: Cần Thơ. Ghi chú: Cần Thơ có chợ nổi.")
    store.write_text("user_two", "Nơi ở: Vũng Tàu.")

    assert written_path == store.path_for("user_one")
    assert store.read_text("user_one") == "Nơi ở: Cần Thơ. Ghi chú: Cần Thơ có chợ nổi."
    assert store.edit_text("user_one", "Cần Thơ", "Hải Phòng") is True
    assert store.read_text("user_one") == "Nơi ở: Hải Phòng. Ghi chú: Cần Thơ có chợ nổi."
    assert store.edit_text("user_one", "chuỗi không tồn tại", "X") is False
    assert store.file_size("user_one") == len(
        "Nơi ở: Hải Phòng. Ghi chú: Cần Thơ có chợ nổi.".encode("utf-8")
    )
    assert store.read_text("user_two") == "Nơi ở: Vũng Tàu."

    with pytest.raises(ValueError):
        store.path_for("../../escape")


def test_compact_trigger(tmp_path: Path) -> None:
    """Verify long threads trigger compaction, keep exact recent messages, and preserve earlier facts."""

    _ = tmp_path
    manager = CompactMemoryManager(threshold_tokens=80, keep_messages=2)
    manager.append("long_thread", "user", "Mình tên là Minh Quân.")
    for idx in range(15):
        manager.append(
            "long_thread",
            "user",
            ("Nội dung kỹ thuật dài dùng để kích hoạt nén lịch sử hội thoại. " * 10) + f"#{idx}",
        )
    manager.append("long_thread", "user", "Tin nhắn gần nhất số 1")
    manager.append("long_thread", "user", "Tin nhắn gần nhất số 2")

    ctx = manager.context("long_thread")
    assert manager.compaction_count("long_thread") >= 2
    assert ctx["compactions"] == manager.compaction_count("long_thread")
    assert ctx["messages"] == [
        {"role": "user", "content": "Tin nhắn gần nhất số 1"},
        {"role": "user", "content": "Tin nhắn gần nhất số 2"},
    ]
    assert "minh quân" in _norm(str(ctx["summary"]))

    manager.append("other_thread", "user", "Tin ngắn độc lập")
    assert manager.compaction_count("other_thread") == 0
    assert len(manager.context("other_thread")["messages"]) == 1


def test_cross_session_recall(tmp_path: Path) -> None:
    """Verify Advanced recalls across new instance and thread, while Baseline forgets in fresh thread."""

    cfg = make_config(tmp_path)
    baseline = BaselineAgent(cfg, force_offline=True)
    baseline.reply("sv_01", "session_1", "Mình tên là Thu Hà. Mình đang sống ở Hải Phòng.")
    same_thread_ans = _norm(baseline.reply("sv_01", "session_1", "Mình tên gì?")["response"])
    fresh_thread_ans = _norm(baseline.reply("sv_01", "session_2", "Mình tên gì?")["response"])

    assert "thu hà" in same_thread_ans
    assert "thu hà" not in fresh_thread_ans
    assert baseline.memory_file_size("sv_01") == 0

    advanced = AdvancedAgent(cfg, force_offline=True)
    advanced.reply("sv_01", "session_1", "Mình tên là Thu Hà. Mình đang sống ở Hải Phòng.")
    assert advanced.memory_file_size("sv_01") > 0

    restarted = AdvancedAgent(cfg, force_offline=True)
    recalled = _norm(
        restarted.reply("sv_01", "session_new", "Tên mình và nơi mình đang sống là gì?")["response"]
    )
    assert "thu hà" in recalled and "hải phòng" in recalled


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    """Compare prompt tokens processed by Baseline vs Advanced on a long 30-turn thread."""

    cfg = make_config(tmp_path)
    baseline = BaselineAgent(cfg, force_offline=True)
    advanced = AdvancedAgent(cfg, force_offline=True)

    for idx in range(30):
        msg = ("Phân tích hệ thống lưu trữ bộ nhớ cho tác tử thông minh trên chuỗi dài. " * 9) + str(idx)
        baseline.reply("reader_x", "stress_long", msg)
        advanced.reply("reader_x", "stress_long", msg)

    assert baseline.compaction_count("stress_long") == 0
    assert advanced.compaction_count("stress_long") > 0
    assert 0 < advanced.prompt_token_usage("stress_long") < baseline.prompt_token_usage("stress_long")


def test_correction_noise_and_imperative_recall_outside_dataset(tmp_path: Path) -> None:
    """Out-of-dataset test: correction, meeting/joke noise, and non-`?` recall prompt do not corrupt profile."""

    cfg = make_config(tmp_path)
    agent = AdvancedAgent(cfg, force_offline=True)

    agent.reply("hoang_minh", "t1", "Mình tên là Hoàng Minh. Mình đang sống ở Cần Thơ. Mình làm data analyst.")
    agent.reply("hoang_minh", "t1", "Mình không còn ở Cần Thơ, giờ mình chuyển sang sống ở Vũng Tàu.")
    agent.reply("hoang_minh", "t1", "Mình không còn làm data analyst nữa, giờ chuyển sang AI researcher.")
    agent.reply("hoang_minh", "t1", "Tokyo chỉ là nơi đi họp, mình không sống ở đó.")
    agent.reply("hoang_minh", "t1", "CEO chỉ là câu đùa, nghề của mình vẫn là AI researcher.")

    restarted = AdvancedAgent(cfg, force_offline=True)
    ans = _norm(
        restarted.reply(
            "hoang_minh",
            "t_recall_1",
            "Nhắc lại giúp mình: tên, nơi ở hiện tại và nghề nghiệp hiện tại.",
        )["response"]
    )
    assert "hoàng minh" in ans and "vũng tàu" in ans and "ai researcher" in ans
    assert "cần thơ" not in ans and "tokyo" not in ans and "data analyst" not in ans and "ceo" not in ans

    # Hỏi lại lần 2 để chắc chắn câu lệnh "Nhắc lại giúp mình: ..." không ghi đè hỏng hồ sơ
    ans2 = _norm(restarted.reply("hoang_minh", "t_recall_2", "Hiện tại mình làm nghề gì?")["response"])
    assert "ai researcher" in ans2


def test_user_isolation_when_reusing_same_thread_name(tmp_path: Path) -> None:
    """Verify two users using the exact same thread_id do not leak profile or compact state."""

    cfg = make_config(tmp_path)
    agent = AdvancedAgent(cfg, force_offline=True)

    agent.reply("alice", "daily", "Mình tên là Alice. Mình ở Cần Thơ. Món ăn yêu thích là phở bò.")
    agent.reply("bob", "daily", "Mình tên là Bob. Mình ở Quy Nhơn. Món ăn yêu thích là bún chả.")

    alice_ans = _norm(agent.reply("alice", "check", "Mình tên gì, ở đâu và thích ăn gì?")["response"])
    bob_ans = _norm(agent.reply("bob", "check", "Mình tên gì, ở đâu và thích ăn gì?")["response"])

    assert "alice" in alice_ans and "cần thơ" in alice_ans and "phở bò" in alice_ans
    assert "bob" not in alice_ans and "quy nhơn" not in alice_ans
    assert "bob" in bob_ans and "quy nhơn" in bob_ans and "bún chả" in bob_ans
    assert "alice" not in bob_ans and "cần thơ" not in bob_ans
