from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import unicodedata

from agent_advanced import AdvancedAgent
from config import load_config
from memory_store import (
    compute_decay_strength,
    extract_profile_updates_with_confidence,
)


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def _make_bonus_config(tmp_path: Path, confidence_threshold: float = 0.7):
    base = load_config(tmp_path)
    state_dir = tmp_path / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    return replace(
        base,
        state_dir=state_dir,
        compact_threshold_tokens=120,
        compact_keep_messages=2,
        live_mode=False,
        confidence_threshold=confidence_threshold,
    )


def test_b1_confidence_threshold_filters_speculative_facts_before_vs_after(tmp_path: Path) -> None:
    """Bonus B1: đối chứng trước (threshold=0.0) và sau (threshold=0.7) với fact tin cậy thấp vs cao."""

    high_conf_msg = "Mình tên là Bảo Trâm. Mình đang sống ở Huế và làm backend engineer."
    low_conf_msg = (
        "Có thể mình sẽ chuyển sang sống ở Singapore năm sau. "
        "Đang tính chuyển sang làm data scientist nhưng chưa chắc."
    )

    scored_high = extract_profile_updates_with_confidence(high_conf_msg)
    scored_low = extract_profile_updates_with_confidence(low_conf_msg)
    assert scored_high["location"][0] == "Huế" and scored_high["location"][1] >= 0.85
    assert scored_low["location"][0] == "Singapore" and scored_low["location"][1] < 0.7
    assert scored_low["profession"][0] == "data scientist" and scored_low["profession"][1] < 0.7

    # TRƯỚC: tắt ngưỡng (threshold=0.0) -> fact suy đoán ghi đè mất fact thật!
    unfiltered_agent = AdvancedAgent(_make_bonus_config(tmp_path / "before", confidence_threshold=0.0), force_offline=True)
    unfiltered_agent.reply("u1", "t1", high_conf_msg)
    unfiltered_agent.reply("u1", "t1", low_conf_msg)
    before_ans = _norm(unfiltered_agent.reply("u1", "t2", "Hiện tại mình ở đâu và làm nghề gì?")["response"])
    assert "singapore" in before_ans and "data scientist" in before_ans

    # SAU: bật ngưỡng mặc định (threshold=0.7) -> chặn fact tin cậy thấp, giữ nguyên fact thật!
    filtered_agent = AdvancedAgent(_make_bonus_config(tmp_path / "after", confidence_threshold=0.7), force_offline=True)
    filtered_agent.reply("u1", "t1", high_conf_msg)
    filtered_agent.reply("u1", "t1", low_conf_msg)
    after_ans = _norm(filtered_agent.reply("u1", "t2", "Hiện tại mình ở đâu và làm nghề gì?")["response"])
    assert "huế" in after_ans and "backend engineer" in after_ans
    assert "singapore" not in after_ans and "data scientist" not in after_ans
    assert len(filtered_agent.filtered_facts_log) >= 2
    assert all(entry["confidence"] < 0.7 for entry in filtered_agent.filtered_facts_log)


def test_b2_controlled_memory_decay_reinforcement_and_false_forgetting_risk(tmp_path: Path) -> None:
    """Bonus B2: kiểm chứng suy giảm xác định theo step/tần suất và rủi ro quên fact còn đúng."""

    # Kiểm tra đơn điệu của công thức suy giảm mũ có tăng cường tần suất
    fresh = compute_decay_strength(last_step=1, access_count=1, current_step=1, half_life=10.0)
    stale = compute_decay_strength(last_step=1, access_count=1, current_step=21, half_life=10.0)
    reinforced = compute_decay_strength(last_step=15, access_count=4, current_step=21, half_life=10.0)
    assert fresh == 1.0 and stale < 0.35 < reinforced

    cfg = _make_bonus_config(tmp_path / "decay")
    agent = AdvancedAgent(cfg, force_offline=True)

    # Bước 1: học 4 fact ổn định
    agent.reply(
        "u_decay",
        "s1",
        "Mình tên là Minh Tuấn. Mình đang sống ở Đà Nẵng. Đồ uống yêu thích là trà đào. Món ăn yêu thích là bún bò.",
    )
    # Bước 2..15: chỉ nhắc/hỏi lại nơi ở nhiều lần; bỏ mặc đồ uống và món ăn
    for idx in range(2, 16):
        if idx in (6, 11, 15):
            agent.reply("u_decay", f"s{idx}", "Hiện tại mình đang ở đâu?")
        else:
            agent.reply("u_decay", f"s{idx}", f"Hôm nay mình đọc tài liệu số {idx}.")

    # Tại bước 22: áp dụng decay với protected_fields=('name',)
    report = agent.apply_memory_decay(
        "u_decay",
        current_step=22,
        half_life=10.0,
        min_strength=0.35,
        protected_fields=("name",),
    )
    assert "name" in report["kept"] and "location" in report["kept"]
    assert "favorite_drink" in report["decayed"] and "favorite_food" in report["decayed"]
    assert report["bytes_after"] < report["bytes_before"]

    # Fact được bảo vệ/nhắc lại vẫn recall được; fact cũ ít nhắc đã bị loại
    ans = _norm(agent.reply("u_decay", "s_check", "Mình tên gì, ở đâu và thích uống gì?")["response"])
    assert "minh tuấn" in ans and "đà nẵng" in ans
    assert "trà đào" not in ans

    # Minh họa rủi ro quên fact còn đúng (false forgetting) khi không bảo vệ `name` và tuổi quá lớn
    risk_report = agent.apply_memory_decay(
        "u_decay",
        current_step=60,
        half_life=10.0,
        min_strength=0.35,
        protected_fields=(),
    )
    assert "name" in risk_report["decayed"]
    ans_after_risk = _norm(agent.reply("u_decay", "s_check2", "Mình tên gì?")["response"])
    assert "minh tuấn" not in ans_after_risk
