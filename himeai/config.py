"""Configuration and path helpers for HimeAI."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

APP_NAME = "HimeAI"
APP_TAGLINE = "your local, offline girlfriend"

PACKAGE_DIR = Path(__file__).resolve().parent
BUILTIN_PERSONALITY_DIR = PACKAGE_DIR / "personalities"
DEFAULT_MODEL = "qwen3:1.7b"

# Small models that fit the <=2B parameter budget. First one is recommended.
RECOMMENDED_MODELS = [
    ("qwen3:1.7b", "Best all-rounder: smart, good personality, ~1.4 GB"),
    ("gemma3:1b", "Tiny and fast, warm conversationalist, ~0.8 GB"),
    ("qwen2.5:1.5b", "Lightweight and reliable, ~1.0 GB"),
    ("llama3.2:1b", "Very fast, simple English chat, ~1.3 GB"),
]

MODEL_PULL_HINT = f"ollama pull {DEFAULT_MODEL}"

PERSONALITY_ORDER = ["yandere", "tsundere", "mommy", "shy", "kuudere", "gothic", "mastermind"]


def app_home() -> Path:
    """Directory for user data (config, database, custom personalities).

    HIMEAI_HOME lets tests or power users relocate everything.
    """
    override = os.environ.get("HIMEAI_HOME")
    if override:
        return Path(override).expanduser().resolve()
    return PACKAGE_DIR


def database_path() -> Path:
    return app_home() / "database" / "himeai.db"


def settings_path() -> Path:
    return app_home() / "config.json"


def custom_personality_dir() -> Path:
    return app_home() / "personalities" / "custom"


def default_host() -> str:
    host = os.environ.get("OLLAMA_HOST") or "http://127.0.0.1:11434"
    return normalize_host(host)


def normalize_host(host: str) -> str:
    host = (host or "").strip() or "http://127.0.0.1:11434"
    if "://" not in host:
        host = "http://" + host
    if host.startswith("0.0.0.0"):
        host = host.replace("0.0.0.0", "127.0.0.1", 1)
    return host.rstrip("/")


def _clamp(value: Any, low: float, high: float, fallback: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return fallback
    if number != number:  # NaN
        return fallback
    return max(low, min(high, number))


@dataclass
class Settings:
    """User-adjustable settings, persisted to config.json."""

    model: str = DEFAULT_MODEL
    host: str = "http://127.0.0.1:11434"
    personality_id: str = "yandere"
    temperature: float = 0.75
    top_p: float = 0.9
    repeat_penalty: float = 1.1
    num_ctx: int = 4096
    max_tokens: int = 220
    history_messages: int = 16
    memory_limit: int = 6
    auto_memory: bool = True
    smart_memory: bool = True
    typing_indicator: bool = True
    stream: bool = True
    first_run: bool = True

    def __post_init__(self) -> None:
        self.model = (str(self.model).strip() or DEFAULT_MODEL)
        self.host = normalize_host(str(self.host))
        self.personality_id = str(self.personality_id or "yandere")
        self.temperature = round(_clamp(self.temperature, 0.0, 1.5, 0.75), 2)
        self.top_p = round(_clamp(self.top_p, 0.1, 1.0, 0.9), 2)
        self.repeat_penalty = round(_clamp(self.repeat_penalty, 1.0, 1.5, 1.1), 2)
        self.num_ctx = int(_clamp(self.num_ctx, 1024, 16384, 4096))
        self.max_tokens = int(_clamp(self.max_tokens, 32, 1024, 220))
        self.history_messages = int(_clamp(self.history_messages, 2, 60, 16))
        self.memory_limit = int(_clamp(self.memory_limit, 0, 20, 6))
        for name in ("auto_memory", "smart_memory", "typing_indicator", "stream", "first_run"):
            setattr(self, name, bool(getattr(self, name)))

    def ollama_options(self) -> dict[str, float | int]:
        return {
            "temperature": self.temperature,
            "top_p": self.top_p,
            "repeat_penalty": self.repeat_penalty,
            "num_ctx": self.num_ctx,
            "num_predict": self.max_tokens,
        }

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["host"] = normalize_host(self.host)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "Settings":
        defaults = cls()
        if not isinstance(data, dict):
            return defaults
        allowed = {f.name for f in fields(cls)}
        clean = {k: v for k, v in data.items() if k in allowed and v is not None}
        try:
            return cls(**clean)
        except Exception:
            return defaults

    @classmethod
    def load(cls, path: Path | None = None) -> "Settings":
        path = path or settings_path()
        try:
            with open(path, "r", encoding="utf-8") as fh:
                return cls.from_dict(json.load(fh))
        except (OSError, ValueError, TypeError):
            return cls()

    def save(self, path: Path | None = None) -> None:
        path = path or settings_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, indent=2, ensure_ascii=False)
        os.replace(tmp, path)
