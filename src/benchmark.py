from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import LabConfig, load_config


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def load_conversations(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)
    if not isinstance(data, list):
        raise ValueError(f"Expected a list of conversations in {path}")
    return data


def recall_points(answer: str, expected: list[str]) -> float:
    if not expected:
        return 1.0
    lower_answer = answer.lower()
    hits = sum(1 for item in expected if item.lower() in lower_answer)
    return hits / len(expected)


def heuristic_quality(answer: str, expected: list[str]) -> float:
    if not answer.strip():
        return 0.0
    recall = recall_points(answer, expected)
    concise_bonus = 1.0 if len(answer.split()) <= 90 else 0.75
    structure_bonus = 1.0 if any(mark in answer for mark in [";", "-", "•", ":"]) else 0.85
    return round(min(1.0, recall * 0.75 + concise_bonus * 0.15 + structure_bonus * 0.10), 3)


def _memory_size(agent, user_id: str) -> int:
    if hasattr(agent, "memory_file_size"):
        return agent.memory_file_size(user_id)
    return 0


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config: LabConfig) -> BenchmarkRow:
    start_sizes = {conv["user_id"]: _memory_size(agent, conv["user_id"]) for conv in conversations}
    recall_scores: list[float] = []
    quality_scores: list[float] = []
    thread_ids: list[str] = []

    for conv in conversations:
        user_id = conv["user_id"]
        train_thread_id = f"{conv['id']}-train"
        thread_ids.append(train_thread_id)
        for turn in conv.get("turns", []):
            agent.reply(user_id, train_thread_id, turn)

        for index, question in enumerate(conv.get("recall_questions", [])):
            recall_thread_id = f"{conv['id']}-recall-{index}"
            thread_ids.append(recall_thread_id)
            answer = agent.reply(user_id, recall_thread_id, question["question"])["content"]
            expected = question.get("expected_contains", [])
            recall_scores.append(recall_points(answer, expected))
            quality_scores.append(heuristic_quality(answer, expected))

    user_ids = {conv["user_id"] for conv in conversations}
    memory_growth = sum(max(0, _memory_size(agent, user_id) - start_sizes.get(user_id, 0)) for user_id in user_ids)
    agent_tokens = sum(agent.token_usage(thread_id) for thread_id in thread_ids)
    prompt_tokens = sum(agent.prompt_token_usage(thread_id) for thread_id in thread_ids)
    compactions = sum(agent.compaction_count(thread_id) for thread_id in thread_ids)

    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=agent_tokens,
        prompt_tokens_processed=prompt_tokens,
        recall_score=round(sum(recall_scores) / len(recall_scores), 3) if recall_scores else 0.0,
        response_quality=round(sum(quality_scores) / len(quality_scores), 3) if quality_scores else 0.0,
        memory_growth_bytes=memory_growth,
        compactions=compactions,
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    headers = [
        "Agent",
        "Agent tokens only",
        "Prompt tokens processed",
        "Cross-session recall",
        "Response quality",
        "Memory growth (bytes)",
        "Compactions",
    ]
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    row.agent_name,
                    str(row.agent_tokens_only),
                    str(row.prompt_tokens_processed),
                    f"{row.recall_score:.3f}",
                    f"{row.response_quality:.3f}",
                    str(row.memory_growth_bytes),
                    str(row.compactions),
                ]
            )
            + " |"
        )
    return "\n".join(lines)


def _fresh_config(config: LabConfig, suite_name: str) -> LabConfig:
    suite_state = config.state_dir / suite_name
    if suite_state.exists():
        shutil.rmtree(suite_state)
    suite_state.mkdir(parents=True, exist_ok=True)
    return LabConfig(
        base_dir=config.base_dir,
        data_dir=config.data_dir,
        state_dir=suite_state,
        compact_threshold_tokens=config.compact_threshold_tokens,
        compact_keep_messages=config.compact_keep_messages,
        model=config.model,
        judge_model=config.judge_model,
    )


def _run_suite(title: str, dataset_path: Path, config: LabConfig, suite_name: str) -> str:
    suite_config = _fresh_config(config, suite_name)
    conversations = load_conversations(dataset_path)
    rows = [
        run_agent_benchmark("Baseline", BaselineAgent(config=suite_config, force_offline=True), conversations, suite_config),
        run_agent_benchmark("Advanced", AdvancedAgent(config=suite_config, force_offline=True), conversations, suite_config),
    ]
    return f"## {title}\n\n" + format_rows(rows)


def main() -> None:
    config = load_config(Path(__file__).resolve().parent.parent)
    sections = [
        _run_suite("Standard Benchmark", config.data_dir / "conversations.json", config, "standard"),
        _run_suite("Long-Context Stress Benchmark", config.data_dir / "advanced_long_context.json", config, "stress"),
    ]
    print("\n\n".join(sections))


if __name__ == "__main__":
    main()
