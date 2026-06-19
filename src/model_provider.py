from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ProviderConfig:
    """Provider configuration shared by offline and live agents."""

    provider: str
    model_name: str
    temperature: float
    api_key: str | None = None
    base_url: str | None = None


def normalize_provider(value: str) -> str:
    provider = (value or "gemini").strip().lower().replace("-", "_")
    aliases = {
        "google": "gemini",
        "google_genai": "gemini",
        "anthorpic": "anthropic",
        "claude": "anthropic",
        "open_router": "openrouter",
        "openai_compatible": "custom",
        "local": "ollama",
    }
    return aliases.get(provider, provider)


def build_chat_model(config: ProviderConfig):
    """Instantiate a LangChain chat model for the selected provider.

    Imports are lazy so offline tests do not require every provider package.
    """

    provider = normalize_provider(config.provider)

    if provider in {"openai", "custom"}:
        from langchain_openai import ChatOpenAI

        kwargs = {
            "model": config.model_name,
            "temperature": config.temperature,
            "api_key": config.api_key,
        }
        if provider == "custom" and config.base_url:
            kwargs["base_url"] = config.base_url
        return ChatOpenAI(**{k: v for k, v in kwargs.items() if v is not None})

    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        kwargs = {
            "model": config.model_name,
            "temperature": config.temperature,
            "google_api_key": config.api_key,
        }
        return ChatGoogleGenerativeAI(**{k: v for k, v in kwargs.items() if v is not None})

    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        kwargs = {
            "model": config.model_name,
            "temperature": config.temperature,
            "api_key": config.api_key,
        }
        return ChatAnthropic(**{k: v for k, v in kwargs.items() if v is not None})

    if provider == "ollama":
        from langchain_ollama import ChatOllama

        kwargs = {
            "model": config.model_name,
            "temperature": config.temperature,
        }
        if config.base_url:
            kwargs["base_url"] = config.base_url
        return ChatOllama(**kwargs)

    if provider == "openrouter":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=config.model_name,
            temperature=config.temperature,
            api_key=config.api_key,
            base_url=config.base_url or "https://openrouter.ai/api/v1",
        )

    raise ValueError(f"Unsupported provider: {config.provider}")
