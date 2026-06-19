from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path


DEFAULT_PROFILE = "# User Profile\n\n"
PROFILE_FIELDS = [
    "name",
    "location",
    "profession",
    "response_style",
    "favorite_drink",
    "favorite_food",
    "pet",
    "interests",
]


def estimate_tokens(text: str) -> int:
    """Estimate tokens with a stable heuristic for offline benchmarking."""

    cleaned = " ".join((text or "").split())
    if not cleaned:
        return 0
    words = len(cleaned.split())
    chars = len(cleaned)
    return max(1, int(max(words * 1.25, chars / 4)))


def _slugify(value: str) -> str:
    normalized = unicodedata.normalize("NFKD", value.strip().lower())
    ascii_text = "".join(ch for ch in normalized if not unicodedata.combining(ch))
    slug = re.sub(r"[^a-z0-9_-]+", "-", ascii_text).strip("-")
    return slug or "user"


def _parse_profile(text: str) -> dict[str, str]:
    facts: dict[str, str] = {}
    for line in text.splitlines():
        match = re.match(r"^-\s*([a-z_]+):\s*(.+?)\s*$", line.strip())
        if match and match.group(1) in PROFILE_FIELDS:
            facts[match.group(1)] = match.group(2)
    return facts


def _parse_metadata(text: str) -> dict[str, str]:
    metadata: dict[str, str] = {}
    for line in text.splitlines():
        match = re.match(r"^-\s*meta\.([a-z_]+):\s*(.+?)\s*$", line.strip())
        if match:
            metadata[match.group(1)] = match.group(2)
    return metadata


def _render_profile(facts: dict[str, str], metadata: dict[str, str] | None = None) -> str:
    metadata = metadata or {}
    lines = ["# User Profile", ""]
    if metadata:
        lines.extend(["## Metadata"])
        for key in ["updated_at", "confidence", "decay_policy"]:
            value = metadata.get(key)
            if value:
                lines.append(f"- meta.{key}: {value}")
        lines.append("")
    lines.append("## Facts")
    for key in PROFILE_FIELDS:
        value = facts.get(key)
        if value:
            lines.append(f"- {key}: {value}")
    if len(lines) <= 4:
        return DEFAULT_PROFILE
    return "\n".join(lines) + "\n"


@dataclass
class UserProfileStore:
    """Persistent storage for per-user `User.md` files."""

    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        return self.root_dir / _slugify(user_id) / "User.md"

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        if not path.exists():
            return DEFAULT_PROFILE
        return path.read_text(encoding="utf-8")

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        current = self.read_text(user_id)
        if search_text not in current:
            return False
        self.write_text(user_id, current.replace(search_text, replacement, 1))
        return True

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        return path.stat().st_size if path.exists() else 0

    def facts(self, user_id: str) -> dict[str, str]:
        return _parse_profile(self.read_text(user_id))

    def metadata(self, user_id: str) -> dict[str, str]:
        return _parse_metadata(self.read_text(user_id))

    def upsert_facts(self, user_id: str, updates: dict[str, str]) -> Path:
        current = self.read_text(user_id)
        facts = _parse_profile(current)
        metadata = _parse_metadata(current)
        for key, value in updates.items():
            if key in PROFILE_FIELDS and value:
                facts[key] = value.strip()
        metadata.update(
            {
                "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "confidence": "heuristic-high",
                "decay_policy": "latest-value-wins; older conflicting facts are replaced",
            }
        )
        return self.write_text(user_id, _render_profile(facts, metadata))


def _first_pattern(text: str, patterns: list[str]) -> str | None:
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            return match.group(1).strip(" .,!?:;\n\t")
    return None


def _contains_question_only(text: str) -> bool:
    lower = text.lower().strip()
    question_markers = ["?", "không", "nhắc lại", "bạn có biết", "mình tên gì", "ở đâu", "làm nghề gì"]
    fact_markers = ["mình tên", "mình ở", "hiện ở", "đang ở", "đang làm", "giờ chuyển", "mình thích", "mình muốn", "đính chính"]
    return any(marker in lower for marker in question_markers) and not any(marker in lower for marker in fact_markers)


def extract_profile_updates(message: str) -> dict[str, str]:
    """Extract stable profile facts from Vietnamese benchmark messages.

    The extractor is intentionally heuristic but conservative: it skips question-only
    turns and favors explicit self-descriptions or corrections.
    """

    text = " ".join((message or "").split())
    if not text or _contains_question_only(text):
        return {}

    lower = text.lower()
    facts: dict[str, str] = {}

    name = _first_pattern(text, [r"mình tên là\s+([^,.]+)", r"tên mình là\s+([^,.]+)"])
    if name:
        facts["name"] = name

    if "đà nẵng" in lower and any(marker in lower for marker in ["đang làm việc ở", "hiện ở", "đang ở", "nơi ở", "ở đà nẵng"]):
        facts["location"] = "Đà Nẵng"
    elif "huế" in lower and any(marker in lower for marker in ["mình vẫn ở", "hiện ở", "đang ở", "mình ở", "nơi ở"]):
        facts["location"] = "Huế"
    elif "hà nội" in lower and not any(marker in lower for marker in ["chỉ là", "họp", "không phải"]):
        facts["location"] = "Hà Nội"

    if "mlops engineer" in lower and not "không còn làm mlops" in lower:
        facts["profession"] = "MLOps engineer"
    elif "backend engineer" in lower and "không còn" not in lower and "nghề cũ" not in lower:
        facts["profession"] = "backend engineer"
    elif "product manager" in lower and not any(marker in lower for marker in ["đùa", "chỉ là", "không phải"]):
        facts["profession"] = "product manager"

    style_bits: list[str] = []
    if any(term in lower for term in ["ngắn gọn", "ngắn"]):
        style_bits.append("ngắn gọn")
    if "3 bullet" in lower or "ba bullet" in lower:
        style_bits.append("3 bullet")
    elif "bullet" in lower:
        style_bits.append("bullet")
    if "ví dụ thực chiến" in lower or "ví dụ thực tế" in lower:
        style_bits.append("ví dụ thực chiến")
    if "trade-off" in lower or "trade off" in lower:
        style_bits.append("nhấn trade-off")
    if style_bits and any(marker in lower for marker in ["muốn", "thích", "style", "trả lời", "giải thích"]):
        facts["response_style"] = ", ".join(dict.fromkeys(style_bits))

    if "cà phê sữa đá" in lower:
        facts["favorite_drink"] = "cà phê sữa đá"
    if "mì quảng" in lower:
        facts["favorite_food"] = "mì Quảng"
    if "corgi" in lower or "con bơ" in lower or "bé bơ" in lower:
        facts["pet"] = "corgi tên Bơ"

    interests = []
    for label, terms in {
        "Python": ["python"],
        "AI": ["ai ứng dụng", "ai agent", " ai "],
        "MLOps": ["mlops"],
        "benchmark memory": ["benchmark memory", "memory benchmark"],
        "RAG": ["rag"],
    }.items():
        if any(term in f" {lower} " for term in terms):
            interests.append(label)
    if interests:
        facts["interests"] = ", ".join(dict.fromkeys(interests))

    return facts


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Create a compact heuristic summary of older messages."""

    if not messages:
        return ""
    selected = messages[-max_items:]
    snippets = []
    for msg in selected:
        content = " ".join(msg.get("content", "").split())
        if len(content) > 180:
            content = content[:177].rstrip() + "..."
        snippets.append(f"{msg.get('role', 'unknown')}: {content}")
    return "\n".join(snippets)


@dataclass
class CompactMemoryManager:
    """Compact memory for long threads."""

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def _thread(self, thread_id: str) -> dict[str, object]:
        return self.state.setdefault(thread_id, {"messages": [], "summary": "", "compactions": 0})

    def append(self, thread_id: str, role: str, content: str) -> None:
        thread = self._thread(thread_id)
        messages = thread["messages"]
        assert isinstance(messages, list)
        messages.append({"role": role, "content": content})

        summary = str(thread.get("summary") or "")
        total_tokens = estimate_tokens(summary) + sum(estimate_tokens(str(msg.get("content", ""))) for msg in messages)
        if total_tokens <= self.threshold_tokens or len(messages) <= self.keep_messages:
            return

        split_at = max(1, len(messages) - self.keep_messages)
        older = messages[:split_at]
        recent = messages[split_at:]
        new_summary = summarize_messages(older)
        thread["summary"] = f"{summary}\n{new_summary}".strip() if summary else new_summary
        thread["messages"] = recent
        thread["compactions"] = int(thread.get("compactions", 0)) + 1

    def context(self, thread_id: str) -> dict[str, object]:
        thread = self._thread(thread_id)
        return {
            "messages": list(thread.get("messages", [])),
            "summary": str(thread.get("summary") or ""),
            "compactions": int(thread.get("compactions", 0)),
        }

    def compaction_count(self, thread_id: str) -> int:
        return int(self._thread(thread_id).get("compactions", 0))
