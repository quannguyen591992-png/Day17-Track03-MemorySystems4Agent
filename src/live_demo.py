from __future__ import annotations

import os

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config


def main() -> None:
    """Run a small live Gemini demo for both agents.

    Required `.env` or environment variables:
    - LLM_PROVIDER=gemini
    - LLM_MODEL=gemini-2.5-flash-lite
    - GEMINI_API_KEY=...
    """

    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    config = load_config()

    print(f"Provider: {config.model.provider}")
    print(f"Model: {config.model.model_name}")
    print(f"Has API key: {bool(config.model.api_key)}")

    baseline = BaselineAgent(config=config, force_offline=False)
    advanced = AdvancedAgent(config=config, force_offline=False)

    print(f"Baseline live model ready: {baseline.langchain_agent is not None}")
    print(f"Advanced live model ready: {advanced.langchain_agent is not None}")

    print("\n--- Baseline live: same thread recall ---")
    print(baseline.reply("demo-user", "baseline-1", "Mình tên là DũngCT Live và đang học memory system cho AI agent.")["content"])
    print(baseline.reply("demo-user", "baseline-1", "Nhắc lại tên mình và mình đang học gì?")["content"])

    print("\n--- Baseline live: new thread should not recall ---")
    print(baseline.reply("demo-user", "baseline-2", "Sang thread mới rồi, nhắc lại tên mình là gì?")["content"])

    print("\n--- Advanced live: persistent memory recall ---")
    print(
        advanced.reply(
            "demo-user",
            "advanced-1",
            "Mình tên là DũngCT Live, hiện ở Huế và đang làm MLOps engineer. "
            "Mình thích trả lời ngắn gọn thành bullet.",
        )["content"]
    )
    print(
        advanced.reply(
            "demo-user",
            "advanced-2",
            "Sang thread mới rồi, nhắc lại tên, nơi ở, nghề nghiệp và style trả lời mình thích.",
        )["content"]
    )


if __name__ == "__main__":
    main()
