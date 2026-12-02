from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import json
from pathlib import Path
import tempfile
import time
from typing import Any
import unicodedata

from tabulate import tabulate

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def load_conversations(path: Path) -> list[dict[str, Any]]:
    """Đọc danh sách hội thoại chuẩn JSON UTF-8 từ đĩa."""

    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON list in {path}")
    return data


def recall_points(answer: str, expected: list[str]) -> float:
    """Chấm recall chuẩn hóa NFC + casefold: đủ tất cả = 1.0, một phần = 0.5, không khớp hoặc expected rỗng = 0.0."""

    if not expected:
        return 0.0
    norm_answer = _norm(answer)
    matched = sum(1 for item in expected if _norm(str(item)) in norm_answer)
    if matched == len(expected):
        return 1.0
    if matched > 0:
        return 0.5
    return 0.0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Chấm chất lượng heuristic offline trong thang [0.0, 5.0].

    Công thức minh bạch (chỉ là heuristic chuỗi, không phải đánh giá ngữ nghĩa của LLM thật):
    - Nếu câu trả lời rỗng: 0.0.
    - Độ phủ fact kỳ vọng (0..3.5): 3.5 * (số expected khớp / tổng expected).
    - Độ rõ ràng (0..1.0): 0.5 nếu từ chối/không biết hoặc quá ngắn (<10 ký tự), 1.0 nếu trả lời cụ thể.
    - Độ gọn gàng (0..0.5): 0.5 nếu độ dài trong [5, 280] ký tự, ngược lại 0.25.
    """

    cleaned = (answer or "").strip()
    if not cleaned:
        return 0.0

    norm_answer = _norm(cleaned)
    if expected:
        matched = sum(1 for item in expected if _norm(str(item)) in norm_answer)
        coverage = matched / len(expected)
    else:
        coverage = 0.0

    fact_score = 3.5 * coverage
    refusal_cues = ("không có thông tin", "chưa có thông tin", "không biết")
    if any(cue in norm_answer for cue in refusal_cues) or len(cleaned) < 10:
        clarity_score = 0.5
    else:
        clarity_score = 1.0

    conciseness_score = 0.5 if 5 <= len(cleaned) <= 280 else 0.25
    total = min(5.0, max(0.0, fact_score + clarity_score + conciseness_score))
    return round(total, 2)


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    """Chạy đánh giá một agent trên danh sách conversations theo đúng giao thức hợp đồng."""

    _ = config
    users = sorted({str(conv["user_id"]) for conv in conversations})
    initial_memory = sum(agent.memory_file_size(uid) for uid in users)

    used_threads: list[str] = []
    recall_scores: list[float] = []
    quality_scores: list[float] = []

    for conv_idx, conv in enumerate(conversations):
        user_id = str(conv["user_id"])
        conv_id = str(conv.get("id", f"conv-{conv_idx}"))
        train_thread = f"{conv_id}-train-{conv_idx}"
        used_threads.append(train_thread)

        for turn in conv.get("turns", []):
            agent.reply(user_id, train_thread, str(turn))

        for q_idx, item in enumerate(conv.get("recall_questions", [])):
            recall_thread = f"{conv_id}-recall-{conv_idx}-{q_idx}"
            used_threads.append(recall_thread)
            result = agent.reply(user_id, recall_thread, str(item["question"]))
            answer = str(result.get("response", ""))
            expected = list(item.get("expected_contains", []))
            recall_scores.append(recall_points(answer, expected))
            quality_scores.append(heuristic_quality(answer, expected))

    agent_tokens_only = sum(agent.token_usage(tid) for tid in used_threads)
    prompt_tokens_processed = sum(agent.prompt_token_usage(tid) for tid in used_threads)
    compactions = sum(agent.compaction_count(tid) for tid in used_threads)
    final_memory = sum(agent.memory_file_size(uid) for uid in users)
    memory_growth_bytes = final_memory - initial_memory

    avg_recall = round(sum(recall_scores) / len(recall_scores), 4) if recall_scores else 0.0
    avg_quality = round(sum(quality_scores) / len(quality_scores), 2) if quality_scores else 0.0

    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=agent_tokens_only,
        prompt_tokens_processed=prompt_tokens_processed,
        recall_score=avg_recall,
        response_quality=avg_quality,
        memory_growth_bytes=memory_growth_bytes,
        compactions=compactions,
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    """Định dạng danh sách BenchmarkRow thành bảng Markdown chuẩn 6 chỉ số."""

    headers = [
        "Agent",
        "Agent tokens only",
        "Prompt tokens processed",
        "Cross-session recall",
        "Response quality",
        "Memory growth (bytes)",
        "Compactions",
    ]
    table_data = [
        [
            row.agent_name,
            row.agent_tokens_only,
            row.prompt_tokens_processed,
            f"{row.recall_score:.2f}",
            f"{row.response_quality:.2f}/5",
            row.memory_growth_bytes,
            row.compactions,
        ]
        for row in rows
    ]
    return tabulate(table_data, headers=headers, tablefmt="github", disable_numparse=True)


def _run_suite(
    title: str,
    dataset_path: Path,
    base_config,
    force_offline: bool = True,
    max_conversations: int | None = None,
) -> str:
    conversations = load_conversations(dataset_path)
    if max_conversations is not None:
        conversations = conversations[:max_conversations]
    total_turns = sum(len(c.get("turns", [])) for c in conversations)
    total_recalls = sum(len(c.get("recall_questions", [])) for c in conversations)

    with tempfile.TemporaryDirectory(prefix="lab18_bench_") as tmp_dir:
        suite_config = replace(base_config, state_dir=Path(tmp_dir))
        baseline = BaselineAgent(suite_config, force_offline=force_offline)
        advanced = AdvancedAgent(suite_config, force_offline=force_offline)
        rows = [
            run_agent_benchmark("Baseline", baseline, conversations, suite_config),
            run_agent_benchmark("Advanced", advanced, conversations, suite_config),
        ]

    header = f"=== {title} ({len(conversations)} conversations, {total_turns} turns, {total_recalls} recall questions) ==="
    return f"{header}\n{format_rows(rows)}"


def main(argv: list[str] | None = None) -> None:
    """Chạy hai suite Standard và Long-Context Stress (mặc định offline; hỗ trợ `--live` cho Bonus B3)."""

    parser = argparse.ArgumentParser(description="Day18 Track3 Memory Benchmark")
    parser.add_argument(
        "--live",
        action="store_true",
        help="Bonus B3: so sánh chế độ live (LLM thật qua .env) với offline trên cùng tập dữ liệu.",
    )
    parser.add_argument(
        "--max-conversations",
        type=int,
        default=None,
        help="Giới hạn số conversation đầu của Standard suite khi chạy thử nghiệm live.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Tuỳ chọn ghi kết quả ra file UTF-8 đồng thời in ra màn hình.",
    )
    args = parser.parse_args(argv)

    root = Path(__file__).resolve().parents[2]
    config = load_config(root)

    if args.live:
        if not config.live_mode:
            raise SystemExit(
                "Live mode chưa bật. Đặt LLM_PROVIDER, LLM_MODEL và LAB_FORCE_OFFLINE=0 trong .env."
            )
        lines: list[str] = [
            f"=== Bonus B3 Live vs Offline Comparison "
            f"(provider={config.model.provider}, model={config.model.model_name}) ==="
        ]
        t0 = time.perf_counter()
        off_table = _run_suite(
            "Offline Reference (same slice)",
            config.data_dir / "conversations.json",
            config,
            force_offline=True,
            max_conversations=args.max_conversations,
        )
        t_off = time.perf_counter() - t0

        t1 = time.perf_counter()
        live_table = _run_suite(
            f"Live Mode ({config.model.provider}:{config.model.model_name})",
            config.data_dir / "conversations.json",
            config,
            force_offline=False,
            max_conversations=args.max_conversations,
        )
        t_live = time.perf_counter() - t1

        lines.extend(
            [
                off_table,
                f"Elapsed (offline): {t_off:.2f}s",
                "",
                live_table,
                f"Elapsed (live): {t_live:.2f}s",
            ]
        )
        rendered = "\n".join(lines)
        print(rendered)
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(rendered + "\n", encoding="utf-8")
        return

    standard_table = _run_suite(
        "Standard Benchmark",
        config.data_dir / "conversations.json",
        config,
        force_offline=True,
    )
    stress_table = _run_suite(
        "Long-Context Stress Benchmark",
        config.data_dir / "advanced_long_context.json",
        config,
        force_offline=True,
    )

    rendered = f"{standard_table}\n\n{stress_table}"
    print(rendered)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
