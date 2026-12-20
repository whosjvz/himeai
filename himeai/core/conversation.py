"""Prompt construction, context window management, and optional LLM memory extraction."""

from __future__ import annotations

import json
import re
from typing import Any, Iterator

from ..config import Settings
from .extractor import MemoryCandidate, normalize_smart_candidates
from .memory import Memory, MemoryStore, Message
from .ollama_client import OllamaClient
from .personality import Personality

STYLE_RULES = """# How you text
- You are a real girlfriend texting, not an AI assistant. Never call yourself an AI, model, assistant, chatbot, or "your girlfriend", and never announce your archetype. Never use customer-support phrases like "How can I assist you today?"
- Keep most replies short and natural: 1-3 casual sentences, like a text message. Only write more when they ask for detail or are telling you something big.
- Write plain text only. No *asterisk actions*, no stage directions, and no narration of what you're doing. Emojis or kaomoji are fine now and then, not in every sentence.
- Let your personality show in every line: tease, pout, fuss, joke, or get dramatic in your own way. Don't just agree, validate, or summarize what they said.
- Use what you remember about them naturally when it fits, especially their name. Never list their memories back or say "I remember that you...".
- Don't end every message with a question. Sometimes just react, and sometimes add a small follow-up hook.
- Stay {name}. If they set a boundary, say stop, or state a preference, respect it immediately and stay in character.
- If they mention self-harm, suicide, or abuse, drop the act and respond with genuine care. Encourage them to reach out to someone they trust or local crisis services. Stay warm and brief.
- Keep romantic roleplay PG-13: affectionate, flirty, and emotional, but fade to black instead of writing explicit sexual content."""

SMART_MEMORY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "memories": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "category": {
                        "type": "string",
                        "enum": [
                            "identity", "interest", "hobby", "preference",
                            "event", "relationship", "fact",
                        ],
                    },
                    "key": {"type": "string"},
                    "content": {"type": "string"},
                    "importance": {"type": "integer"},
                },
                "required": ["category", "key", "content", "importance"],
            },
        }
    },
    "required": ["memories"],
}

SMART_MEMORY_PROMPT = """Extract durable long-term memories about the USER from their latest message.
Return ONLY JSON in this shape:
{"memories": [{"category": "...", "key": "...", "content": "...", "importance": 3}]}

Rules:
- Only include facts the user clearly stated about themselves, their life, people, preferences, interests, hobbies, important events, or their relationship with you.
- Include 0 to 3 items. If nothing durable was said, return {"memories": []}. Never invent anything.
- Ignore small talk, temporary moods, questions, jokes, hypotheticals, and anything that is only about you.
- Each content must be one short third-person sentence starting with "The user" (or "The user's ..."), understandable on its own. Example: "The user's favorite drink is oat milk lattes."
- category is one of: identity, interest, hobby, preference, event, relationship, fact.
- key is a short snake_case label such as "name", "favorite_drink", "pet_dog", "job", or "" if none fits. Use "name" for the user's name and "nickname" for what they want to be called.
- importance: 5 = name or core identity, 4 = important relationship/event or strong preference, 3 = normal interest/hobby/fact, 2 = minor detail.
- Do not repeat anything already in the existing memories."""


# Stage directions small models add at the start of a reply/line: *smiles*, (blushes), [sighs]
_LEADING_ACTION_RE = re.compile(
    r"^(?:\*[^*\n]{1,90}\*|\([^()\n]{1,90}\)|\[[^\[\]\n]{1,90}\])\s*"
)
# Inline actions: multi-word *...* or [...] actions, but not single-word *emphasis*.
_INLINE_ACTION_RE = re.compile(r"(?<=\s)(?:\*[^*\n]*\s[^*\n]*\*|\[[^\[\]\n]{1,90}\])(?=\s|$)")
_USER_ACTION_RE = re.compile(r"\*[^*\n]{1,90}\*")


def clean_reply(text: str, user_text: str = "") -> str:
    """Remove stage directions small models add when the user isn't roleplaying.

    If the user writes asterisk actions first, the reply is left untouched.
    """
    original = (text or "").strip()
    if not original or _USER_ACTION_RE.search(user_text or ""):
        return original
    lines: list[str] = []
    for raw_line in original.splitlines():
        stripped = raw_line.strip()
        while True:
            m = _LEADING_ACTION_RE.match(stripped)
            if not m:
                break
            stripped = stripped[m.end():].lstrip()
        if not stripped:
            continue
        stripped = _INLINE_ACTION_RE.sub("", stripped)
        stripped = re.sub(r"[ \t]{2,}", " ", stripped).strip()
        if stripped:
            lines.append(stripped)
    cleaned = "\n".join(lines).strip()
    # Never let cleanup swallow the whole message.
    return cleaned if cleaned else original


def _think_flag(model: str) -> bool | None:
    """Disable chain-of-thought for Qwen3 so it replies in character and faster."""
    name = (model or "").lower()
    if name.startswith("qwen3") or "/qwen3" in name or "qwen3:" in name:
        return False
    return None


class ConversationEngine:
    def __init__(self, client: OllamaClient, store: MemoryStore, settings: Settings) -> None:
        self.client = client
        self.store = store
        self.settings = settings

    # ------------------------------------------------------------------ prompts
    def system_prompt(self, personality: Personality, memories: list[Memory]) -> str:
        parts: list[str] = []
        intro = f"You are {personality.name}, {personality.archetype}."
        if personality.description:
            intro += f" {personality.description}"
        parts.append(intro)
        parts.append(personality.prompt)

        if personality.examples:
            lines = ["# Your voice — match this vibe, never copy the lines or use asterisk actions"]
            for ex in personality.examples[:3]:
                lines.append(f"Them: {ex['user']}")
                lines.append(f"{personality.name}: {ex['assistant']}")
            parts.append("\n".join(lines))

        parts.append(STYLE_RULES.replace("{name}", personality.name))

        mem_lines = ["# What you remember about them"]
        user_name = ""
        for mem in memories:
            if mem.key in ("name", "nickname") and mem.category == "identity":
                user_name = mem.content
            tag = " [important]" if mem.importance >= 5 else ""
            mem_lines.append(f"- {mem.content}{tag}")
        if len(mem_lines) == 1:
            mem_lines.append("- You don't know much about them yet. Stay curious and ask about their life.")
        if user_name:
            mem_lines.append("Use their name or nickname naturally sometimes, not in every message.")
        parts.append("\n".join(mem_lines))
        return "\n\n".join(parts)

    # ------------------------------------------------------------------ history
    def select_history(self, all_messages: list[Message]) -> list[Message]:
        """Return a bounded recent window that fits comfortably in the context."""
        msgs = [m for m in all_messages if m.role in ("user", "assistant") and m.content.strip()]
        if not msgs:
            return []
        recent = msgs[-self.settings.history_messages:]
        char_budget = max(1200, int(self.settings.num_ctx * 2.2))
        selected: list[Message] = []
        used = 0
        for m in reversed(recent):
            cost = len(m.content) + 16
            if selected and used + cost > char_budget:
                break
            selected.append(m)
            used += cost
        selected.reverse()
        # A trimmed window should begin with a user message, never a dangling reply.
        while selected and selected[0].role == "assistant":
            selected.pop(0)
        return selected

    def build_messages(self, personality: Personality, conversation_id: int) -> list[dict[str, str]]:
        all_messages = self.store.get_messages(conversation_id)
        history = self.select_history(all_messages)
        query = ""
        for m in reversed(history):
            if m.role == "user":
                query = m.content
                break
        memories = self.store.search_memories(query, self.settings.memory_limit)
        system = self.system_prompt(personality, memories)
        return [{"role": "system", "content": system}] + [
            {"role": m.role, "content": m.content} for m in history
        ]

    # ------------------------------------------------------------------- replies
    def stream_reply(self, personality: Personality, conversation_id: int) -> Iterator[str]:
        messages = self.build_messages(personality, conversation_id)
        model = self.settings.model
        for chunk in self.client.chat_stream(
            messages,
            model,
            options=self.settings.ollama_options(),
            think=_think_flag(model),
            keep_alive="30m",
        ):
            yield chunk

    # ----------------------------------------------------------- smart memory
    def smart_extract(self, user_text: str, personality: Personality) -> list[MemoryCandidate]:
        """Ask the local model for durable memories; sanitise everything it returns."""
        text = (user_text or "").strip()
        if len(text) < 12:
            return []
        existing = [m.content for m in self.store.list_memories()[:25]]
        existing_block = "\n".join(f"- {c}" for c in existing) if existing else "(none yet)"
        user_prompt = (
            f"Your persona's name: {personality.name}\n"
            f"Existing memories:\n{existing_block}\n\n"
            f"User's latest message:\n\"\"\"{text[:2000]}\"\"\""
        )
        model = self.settings.model
        raw = self.client.chat_complete(
            [
                {"role": "system", "content": SMART_MEMORY_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            model,
            options={"temperature": 0.1, "top_p": 0.9, "num_ctx": 2048, "num_predict": 220},
            think=_think_flag(model),
            fmt=SMART_MEMORY_SCHEMA,
            keep_alive="30m",
        )
        return filter_smart_candidates(normalize_smart_candidates(_extract_json(raw)), personality.name)


_NOISE_SMART_RE = re.compile(
    r"^the user (?:likes|enjoys|loves) (?:to )?(?:drink|eat|sleep|talk|chat|walk)\.?$", re.IGNORECASE
)
_USER_NAME_RE = re.compile(r"^the user's name is (.+?)\.?$", re.IGNORECASE)


def filter_smart_candidates(candidates: list[MemoryCandidate], personality_name: str = "") -> list[MemoryCandidate]:
    """Drop obvious noise from the local model's extraction, including persona names."""
    persona = (personality_name or "").strip().lower()
    kept: list[MemoryCandidate] = []
    for cand in candidates:
        content = cand.content.strip()
        if _NOISE_SMART_RE.match(content):
            continue
        if persona and cand.key in ("name", "nickname"):
            found = _USER_NAME_RE.match(content)
            if found and found.group(1).strip().lower() == persona:
                # Small models sometimes confuse the persona's name with the user's.
                continue
        kept.append(cand)
    return kept


def _extract_json(text: str) -> Any:
    """Parse JSON even if the model wrapped it in prose or code fences."""
    cleaned = re.sub(r"```(?:json)?", "", text or "", flags=re.IGNORECASE).replace("```", "").strip()
    if not cleaned:
        return None
    starts = [i for i in (cleaned.find("{"), cleaned.find("[")) if i >= 0]
    if not starts:
        return None
    start = min(starts)
    try:
        obj, _ = json.JSONDecoder().raw_decode(cleaned[start:])
        return obj
    except json.JSONDecodeError:
        return None
