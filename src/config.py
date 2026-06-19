from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from model_provider import ProviderConfig, normalize_provider


@dataclass
class LabConfig:
    """Shared configuration for the memory systems lab."""

    base_dir: Path
    data_dir: Path
    state_dir: Path
    compact_threshold_tokens: int
    compact_keep_messages: int
    model: ProviderConfig
    judge_model: ProviderConfig


def _load_dotenv_if_available(root: Path) -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv(root / ".env")


def _provider_config(prefix: str, default_provider: str, default_model: str) -> ProviderConfig:
    provider = normalize_provider(os.getenv(f"{prefix}_PROVIDER") or os.getenv("LLM_PROVIDER") or default_provider)
    model_name = os.getenv(f"{prefix}_MODEL") or os.getenv("LLM_MODEL") or default_model
    temperature = float(os.getenv(f"{prefix}_TEMPERATURE") or os.getenv("LLM_TEMPERATURE") or "0")

    api_key_map = {
        "openai": os.getenv("OPENAI_API_KEY"),
        "custom": os.getenv("CUSTOM_API_KEY") or os.getenv("OPENAI_API_KEY"),
        "gemini": os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"),
        "anthropic": os.getenv("ANTHROPIC_API_KEY"),
        "ollama": None,
        "openrouter": os.getenv("OPENROUTER_API_KEY"),
    }
    base_url_map = {
        "custom": os.getenv("CUSTOM_BASE_URL"),
        "ollama": os.getenv("OLLAMA_BASE_URL"),
        "openrouter": os.getenv("OPENROUTER_BASE_URL") or "https://openrouter.ai/api/v1",
    }

    return ProviderConfig(
        provider=provider,
        model_name=model_name,
        temperature=temperature,
        api_key=api_key_map.get(provider),
        base_url=base_url_map.get(provider),
    )


def load_config(base_dir: Path | None = None) -> LabConfig:
    """Load environment variables and return a complete lab config."""

    root = (base_dir or Path(__file__).resolve().parent.parent).resolve()
    _load_dotenv_if_available(root)

    state_dir = Path(os.getenv("LAB_STATE_DIR") or root / "state").resolve()
    state_dir.mkdir(parents=True, exist_ok=True)

    provider = normalize_provider(os.getenv("LLM_PROVIDER") or "gemini")
    default_model = os.getenv("LLM_MODEL") or "gemini-2.5-flash-lite"

    return LabConfig(
        base_dir=root,
        data_dir=root / "data",
        state_dir=state_dir,
        compact_threshold_tokens=int(os.getenv("COMPACT_THRESHOLD_TOKENS") or "1200"),
        compact_keep_messages=int(os.getenv("COMPACT_KEEP_MESSAGES") or "6"),
        model=_provider_config("MODEL", provider, default_model),
        judge_model=_provider_config("JUDGE", provider, os.getenv("JUDGE_MODEL") or default_model),
    )
