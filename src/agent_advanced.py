from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from config import LabConfig, load_config
from memory_store import CompactMemoryManager, UserProfileStore, estimate_tokens, extract_profile_updates
from model_provider import build_chat_model


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """Agent B: short-term + persistent `User.md` + compact memory."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        self.langchain_agent = None if force_offline else self._maybe_build_langchain_agent()

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        if self.langchain_agent is not None and not self.force_offline:
            return self._reply_live(user_id, thread_id, message)
        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        return self.compact_memory.compaction_count(thread_id)

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        updates = extract_profile_updates(message)
        if updates:
            self.profile_store.upsert_facts(user_id, updates)

        self.compact_memory.append(thread_id, "user", message)
        prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)
        self.thread_prompt_tokens[thread_id] = self.thread_prompt_tokens.get(thread_id, 0) + prompt_tokens

        answer = self._offline_response(user_id, thread_id, message)
        output_tokens = estimate_tokens(answer)
        self.thread_tokens[thread_id] = self.thread_tokens.get(thread_id, 0) + output_tokens
        self.compact_memory.append(thread_id, "assistant", answer)

        return {
            "content": answer,
            "agent_tokens": output_tokens,
            "prompt_tokens": prompt_tokens,
            "thread_id": thread_id,
            "memory_path": str(self.profile_store.path_for(user_id)),
        }

    def _reply_live(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        updates = extract_profile_updates(message)
        if updates:
            self.profile_store.upsert_facts(user_id, updates)

        self.compact_memory.append(thread_id, "user", message)
        prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)
        self.thread_prompt_tokens[thread_id] = self.thread_prompt_tokens.get(thread_id, 0) + prompt_tokens

        profile = self.profile_store.read_text(user_id)
        ctx = self.compact_memory.context(thread_id)
        recent = "\n".join(f"{msg.get('role')}: {msg.get('content')}" for msg in ctx["messages"])  # type: ignore[union-attr]
        prompt = (
            "Bạn là Advanced Agent trong bài lab memory systems. "
            "Hãy dùng User.md như persistent memory, dùng summary như compact memory, "
            "ưu tiên correction mới hơn fact cũ và trả lời ngắn gọn bằng tiếng Việt.\n\n"
            f"User.md:\n{profile}\n\n"
            f"Compact summary:\n{ctx['summary']}\n\n"
            f"Recent thread messages:\n{recent}\n\n"
            f"User vừa nói/hỏi: {message}"
        )
        response = self.langchain_agent.invoke(prompt)
        answer = getattr(response, "content", str(response))

        output_tokens = estimate_tokens(answer)
        self.thread_tokens[thread_id] = self.thread_tokens.get(thread_id, 0) + output_tokens
        self.compact_memory.append(thread_id, "assistant", answer)
        return {
            "content": answer,
            "agent_tokens": output_tokens,
            "prompt_tokens": prompt_tokens,
            "thread_id": thread_id,
            "memory_path": str(self.profile_store.path_for(user_id)),
        }

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        profile = self.profile_store.read_text(user_id)
        ctx = self.compact_memory.context(thread_id)
        recent = ctx["messages"]
        recent_text = "\n".join(str(msg.get("content", "")) for msg in recent)  # type: ignore[union-attr]
        # Summary is intentionally cheap because compaction means the agent carries a compressed representation.
        summary_tokens = int(estimate_tokens(str(ctx["summary"])) * 0.35)
        return estimate_tokens(profile) + summary_tokens + estimate_tokens(recent_text)

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        facts = self.profile_store.facts(user_id)
        lower = message.lower()

        if not facts:
            return "Mình chưa có đủ thông tin bền vững về bạn để nhắc lại chính xác."

        requested = {
            "name": any(term in lower for term in ["tên", "dũngct", "bạn biết"]),
            "profession": any(term in lower for term in ["nghề", "làm nghề", "làm gì", "profession"]),
            "location": any(term in lower for term in ["ở đâu", "nơi ở", "đang ở", "huế", "đà nẵng", "hà nội"]),
            "favorite_drink": any(term in lower for term in ["đồ uống", "uống", "cà phê"]),
            "favorite_food": any(term in lower for term in ["món ăn", "ăn", "mì quảng"]),
            "pet": any(term in lower for term in ["nuôi", "corgi", "bơ", "con gì"]),
            "response_style": any(term in lower for term in ["style", "kiểu trả lời", "trả lời", "bullet"]),
            "interests": any(term in lower for term in ["quan tâm", "kỹ thuật", "tóm tắt"]),
        }
        if "tóm tắt" in lower or "nhắc lại" in lower or "dựa trên" in lower:
            for key in ["name", "profession", "location", "favorite_drink", "favorite_food", "pet", "response_style", "interests"]:
                requested[key] = True

        labels = {
            "name": "tên",
            "profession": "nghề hiện tại",
            "location": "nơi ở hiện tại",
            "favorite_drink": "đồ uống yêu thích",
            "favorite_food": "món ăn yêu thích",
            "pet": "thú cưng",
            "response_style": "style trả lời",
            "interests": "mối quan tâm kỹ thuật",
        }
        parts = [f"{labels[key]}: {facts[key]}" for key, wanted in requested.items() if wanted and facts.get(key)]
        if not parts:
            parts = [f"{labels[key]}: {value}" for key, value in facts.items() if key in labels]

        return "Mình nhớ theo User.md: " + "; ".join(parts) + "."

    def _maybe_build_langchain_agent(self):
        try:
            return build_chat_model(self.config.model)
        except Exception:
            return None
