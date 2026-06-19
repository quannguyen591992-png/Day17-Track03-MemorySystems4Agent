from __future__ import annotations

from pathlib import Path

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import LabConfig, load_config
from memory_store import CompactMemoryManager, UserProfileStore, extract_profile_updates
from model_provider import ProviderConfig


def make_config(tmp_path: Path) -> LabConfig:
    return LabConfig(
        base_dir=tmp_path,
        data_dir=tmp_path / "data",
        state_dir=tmp_path / "state",
        compact_threshold_tokens=80,
        compact_keep_messages=4,
        model=ProviderConfig(provider="gemini", model_name="gemini-1.5-flash", temperature=0.0),
        judge_model=ProviderConfig(provider="gemini", model_name="gemini-1.5-flash", temperature=0.0),
    )


def test_default_config_uses_gemini_flash_lite(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.setenv("LAB_STATE_DIR", str(tmp_path / "state"))

    config = load_config(tmp_path)

    assert config.model.provider == "gemini"
    assert config.model.model_name == "gemini-2.5-flash-lite"
    assert config.judge_model.model_name == "gemini-2.5-flash-lite"


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    store = UserProfileStore(tmp_path / "profiles")

    assert "# User Profile" in store.read_text("Dũng CT")
    path = store.write_text("Dũng CT", "# User Profile\n\n- name: DũngCT\n- location: Đà Nẵng\n")

    assert path.exists()
    assert path.name == "User.md"
    assert "Đà Nẵng" in store.read_text("Dũng CT")
    assert store.edit_text("Dũng CT", "Đà Nẵng", "Huế") is True
    assert "Huế" in store.read_text("Dũng CT")
    assert store.file_size("Dũng CT") > 0


def test_user_profile_upsert_adds_metadata(tmp_path: Path) -> None:
    store = UserProfileStore(tmp_path / "profiles")

    store.upsert_facts("dungct", {"name": "DũngCT", "profession": "backend engineer"})
    store.upsert_facts("dungct", {"profession": "MLOps engineer"})
    text = store.read_text("dungct")
    metadata = store.metadata("dungct")

    assert "## Metadata" in text
    assert metadata["confidence"] == "heuristic-high"
    assert "latest-value-wins" in metadata["decay_policy"]
    assert store.facts("dungct")["profession"] == "MLOps engineer"
    assert "backend engineer" not in store.facts("dungct").values()


def test_extract_profile_updates_handles_corrections_and_confidence() -> None:
    facts = extract_profile_updates(
        "Mình không còn làm backend engineer nữa, giờ chuyển sang MLOps engineer. "
        "Mình vẫn ở Huế và muốn trả lời ngắn gọn thành bullet có ví dụ thực chiến."
    )

    assert facts["profession"] == "MLOps engineer"
    assert facts["location"] == "Huế"
    assert "ngắn gọn" in facts["response_style"]
    assert "confidence" not in facts
    assert extract_profile_updates("Bạn có nhớ mình tên gì không?") == {}


def test_compact_trigger(tmp_path: Path) -> None:
    manager = CompactMemoryManager(threshold_tokens=30, keep_messages=2)

    for index in range(8):
        manager.append("thread-1", "user", f"Đây là message rất dài số {index} về Python và AI agent memory benchmark.")

    ctx = manager.context("thread-1")
    assert ctx["compactions"] > 0
    assert ctx["summary"]
    assert len(ctx["messages"]) <= 2


def test_cross_session_recall(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    baseline = BaselineAgent(config=config, force_offline=True)
    advanced = AdvancedAgent(config=config, force_offline=True)

    for agent in (baseline, advanced):
        agent.reply("dungct", "thread-a", "Mình tên là DũngCT.")
        agent.reply("dungct", "thread-a", "Mình không còn làm backend engineer nữa, giờ chuyển sang MLOps engineer.")
        agent.reply("dungct", "thread-a", "Mình đang ở Huế và thích cà phê sữa đá.")

    baseline_answer = baseline.reply("dungct", "thread-b", "Hiện tại mình làm nghề gì và đang ở đâu?")["content"]
    advanced_answer = advanced.reply("dungct", "thread-b", "Hiện tại mình làm nghề gì và đang ở đâu?")["content"]

    assert "MLOps engineer" not in baseline_answer
    assert "Huế" not in baseline_answer
    assert "MLOps engineer" in advanced_answer
    assert "Huế" in advanced_answer


def test_advanced_handles_stress_corrections(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    agent = AdvancedAgent(config=config, force_offline=True)

    agent.reply("stress", "long", "Mình tên là DũngCT Stress, hiện ở Huế và đang làm MLOps engineer.")
    agent.reply("stress", "long", "Từ tuần này mình đang làm việc ở Đà Nẵng vài tháng. Nghề vẫn là MLOps engineer.")
    agent.reply("stress", "long", "Product manager chỉ là câu đùa, Hà Nội chỉ là nơi họp hai ngày.")
    answer = agent.reply("stress", "new", "Đâu mới là nghề nghiệp và nơi ở hiện tại của mình?")["content"]

    assert "MLOps engineer" in answer
    assert "Đà Nẵng" in answer
    assert "product manager" not in answer.lower()
    assert "Hà Nội" not in answer


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    baseline = BaselineAgent(config=config, force_offline=True)
    advanced = AdvancedAgent(config=config, force_offline=True)

    for index in range(30):
        message = (
            f"Lượt {index}: mình đang viết benchmark memory rất dài cho Python AI agent. "
            "Mình thích trả lời ngắn gọn, có bullet và ví dụ thực chiến."
        )
        baseline.reply("dungct", "long", message)
        advanced.reply("dungct", "long", message)

    assert advanced.compaction_count("long") > 0
    assert advanced.prompt_token_usage("long") < baseline.prompt_token_usage("long")
