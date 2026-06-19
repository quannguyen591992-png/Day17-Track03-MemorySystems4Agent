from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import estimate_tokens, extract_profile_updates
from model_provider import build_chat_model


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


class BaselineAgent:
    """Agent A: within-session memory only, no persistent profile."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}
        self.langchain_agent = None if force_offline else self._maybe_build_langchain_agent()

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        if self.langchain_agent is not None and not self.force_offline:
            return self._reply_live(thread_id, message)
        return self._reply_offline(thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return self.sessions.get(thread_id, SessionState()).token_usage

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.sessions.get(thread_id, SessionState()).prompt_tokens_processed

    def compaction_count(self, thread_id: str) -> int:
        return 0

    def _session(self, thread_id: str) -> SessionState:
        return self.sessions.setdefault(thread_id, SessionState())

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        session = self._session(thread_id)
        prompt_tokens = sum(estimate_tokens(msg["content"]) for msg in session.messages) + estimate_tokens(message)
        session.prompt_tokens_processed += prompt_tokens
        session.messages.append({"role": "user", "content": message})

        answer = self._offline_response(session, message)
        output_tokens = estimate_tokens(answer)
        session.token_usage += output_tokens
        session.messages.append({"role": "assistant", "content": answer})

        return {
            "content": answer,
            "agent_tokens": output_tokens,
            "prompt_tokens": prompt_tokens,
            "thread_id": thread_id,
        }

    def _reply_live(self, thread_id: str, message: str) -> dict[str, Any]:
        session = self._session(thread_id)
        prompt_tokens = sum(estimate_tokens(msg["content"]) for msg in session.messages) + estimate_tokens(message)
        session.prompt_tokens_processed += prompt_tokens
        session.messages.append({"role": "user", "content": message})

        history = "\n".join(f"{msg['role']}: {msg['content']}" for msg in session.messages[-12:])
        prompt = (
            "Bạn là Baseline Agent trong bài lab memory systems. "
            "Chỉ dùng lịch sử trong thread hiện tại, không giả vờ có memory dài hạn.\n\n"
            f"Lịch sử thread:\n{history}\n\nTrả lời ngắn gọn bằng tiếng Việt."
        )
        response = self.langchain_agent.invoke(prompt)
        answer = getattr(response, "content", str(response))

        output_tokens = estimate_tokens(answer)
        session.token_usage += output_tokens
        session.messages.append({"role": "assistant", "content": answer})
        return {
            "content": answer,
            "agent_tokens": output_tokens,
            "prompt_tokens": prompt_tokens,
            "thread_id": thread_id,
        }

    def _offline_response(self, session: SessionState, message: str) -> str:
        facts: dict[str, str] = {}
        for msg in session.messages:
            if msg["role"] == "user":
                facts.update(extract_profile_updates(msg["content"]))

        lower = message.lower()
        if any(term in lower for term in ["mình tên", "tên mình", "mình làm", "nghề", "ở đâu", "đang ở", "đồ uống", "món ăn", "nuôi", "style", "kiểu trả lời", "tóm tắt"]):
            if facts:
                parts = []
                labels = {
                    "name": "tên",
                    "profession": "nghề hiện tại",
                    "location": "nơi ở hiện tại",
                    "favorite_drink": "đồ uống yêu thích",
                    "favorite_food": "món ăn yêu thích",
                    "pet": "thú cưng",
                    "response_style": "style trả lời",
                    "interests": "mối quan tâm",
                }
                for key, label in labels.items():
                    if key in facts:
                        parts.append(f"{label}: {facts[key]}")
                return "Trong thread này mình nhớ: " + "; ".join(parts) + "."
            return "Mình không có memory dài hạn trong thread mới nên chưa biết thông tin đó."

        updates = extract_profile_updates(message)
        if updates:
            return "Mình đã ghi nhận trong thread hiện tại, nhưng baseline sẽ không nhớ qua thread mới."
        return "Mình đã nhận được message của bạn trong thread hiện tại."

    def _maybe_build_langchain_agent(self):
        try:
            return build_chat_model(self.config.model)
        except Exception:
            return None
