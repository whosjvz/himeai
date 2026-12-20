"""Personality loading, validation, and CRUD for built-in and custom presets."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..config import (
    BUILTIN_PERSONALITY_DIR,
    PERSONALITY_ORDER,
    custom_personality_dir,
)


class PersonalityError(Exception):
    """Raised when a personality is invalid or cannot be saved."""


def slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", (text or "").lower()).strip("-")
    return slug or "custom"


def _clean_color(color: Any, fallback: str = "#ff7eb6") -> str:
    if isinstance(color, str) and re.fullmatch(r"#[0-9a-fA-F]{6}", color.strip()):
        return color.strip().lower()
    return fallback


@dataclass
class Personality:
    id: str
    name: str
    archetype: str
    prompt: str
    tagline: str = ""
    description: str = ""
    traits: list[str] = field(default_factory=list)
    emoji: str = "💗"
    color: str = "#ff7eb6"
    greeting: str = ""
    examples: list[dict[str, str]] = field(default_factory=list)
    builtin: bool = False
    source_path: Path | None = None

    @property
    def label(self) -> str:
        return f"{self.name} · {self.archetype}"

    def validate(self) -> list[str]:
        errors: list[str] = []
        if not self.name.strip():
            errors.append("Name cannot be empty.")
        if not self.archetype.strip():
            errors.append("Archetype / title cannot be empty.")
        if not self.prompt.strip():
            errors.append("System prompt cannot be empty.")
        if len(self.prompt.strip()) < 30:
            errors.append("System prompt is too short — give her at least a couple of sentences of character.")
        if not re.fullmatch(r"#[0-9a-fA-F]{6}", self.color or ""):
            errors.append("Color must be a hex code like #ff7eb6.")
        return errors

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "id": self.id,
            "name": self.name,
            "archetype": self.archetype,
            "tagline": self.tagline,
            "description": self.description,
            "traits": list(self.traits),
            "emoji": self.emoji,
            "color": self.color,
            "greeting": self.greeting,
            "prompt": self.prompt,
            "examples": list(self.examples),
        }
        if self.builtin:
            data["builtin"] = True
        return data

    @classmethod
    def from_dict(
        cls,
        data: dict[str, Any],
        *,
        builtin: bool = False,
        source_path: Path | None = None,
    ) -> "Personality":
        if not isinstance(data, dict):
            raise PersonalityError("Personality file must contain a JSON object.")
        pid = str(data.get("id") or "").strip()
        name = str(data.get("name") or "").strip()
        archetype = str(data.get("archetype") or data.get("title") or "Custom").strip()
        prompt = str(data.get("prompt") or "").strip()
        if not pid or not name or not prompt:
            raise PersonalityError("Personality needs an id, name, and prompt.")

        traits_raw = data.get("traits") or []
        if isinstance(traits_raw, str):
            traits = [t.strip() for t in traits_raw.split(",") if t.strip()]
        else:
            traits = [str(t).strip() for t in traits_raw if str(t).strip()]

        examples: list[dict[str, str]] = []
        for ex in data.get("examples") or []:
            if isinstance(ex, dict) and ex.get("user") and ex.get("assistant"):
                examples.append({"user": str(ex["user"]), "assistant": str(ex["assistant"])})

        return cls(
            id=pid,
            name=name,
            archetype=archetype,
            prompt=prompt,
            tagline=str(data.get("tagline") or "").strip(),
            description=str(data.get("description") or "").strip(),
            traits=traits,
            emoji=str(data.get("emoji") or "💗").strip() or "💗",
            color=_clean_color(data.get("color")),
            greeting=str(data.get("greeting") or "").strip(),
            examples=examples,
            builtin=builtin,
            source_path=source_path,
        )

    @classmethod
    def from_file(cls, path: Path, *, builtin: bool) -> "Personality":
        try:
            with open(path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
        except OSError as exc:
            raise PersonalityError(f"Could not read {path.name}: {exc}") from exc
        except json.JSONDecodeError as exc:
            raise PersonalityError(f"{path.name} is not valid JSON: {exc}") from exc
        p = cls.from_dict(data, builtin=builtin, source_path=path)
        p.builtin = builtin
        return p


class PersonalityManager:
    """Loads built-in presets from JSON and manages custom ones as JSON files."""

    def __init__(
        self,
        builtin_dir: Path | None = None,
        custom_dir: Path | None = None,
    ) -> None:
        self.builtin_dir = Path(builtin_dir or BUILTIN_PERSONALITY_DIR)
        self.custom_dir = Path(custom_dir or custom_personality_dir())
        self.load_errors: list[str] = []

    def _load_dir(self, directory: Path, builtin: bool) -> list[Personality]:
        if not directory.is_dir():
            return []
        items: list[Personality] = []
        for path in sorted(directory.glob("*.json")):
            try:
                items.append(Personality.from_file(path, builtin=builtin))
            except PersonalityError as exc:
                self.load_errors.append(str(exc))
        return items

    def list(self) -> list[Personality]:
        self.load_errors = []
        builtin_items = self._load_dir(self.builtin_dir, builtin=True)
        order = {pid: i for i, pid in enumerate(PERSONALITY_ORDER)}
        builtin_items.sort(key=lambda p: (order.get(p.id, 999), p.name.lower()))
        builtin_ids = {p.id for p in builtin_items}

        custom_items = self._load_dir(self.custom_dir, builtin=False)
        seen = set(builtin_ids)
        unique_custom: list[Personality] = []
        for p in sorted(custom_items, key=lambda p: p.name.lower()):
            if p.id in seen:
                self.load_errors.append(
                    f"Custom personality '{p.id}' was skipped because its id is already used."
                )
                continue
            seen.add(p.id)
            unique_custom.append(p)
        return builtin_items + unique_custom

    def get(self, personality_id: str) -> Personality | None:
        for p in self.list():
            if p.id == personality_id:
                return p
        return None

    def default(self) -> Personality:
        items = self.list()
        if not items:
            # Should never happen in a normal install, but keep the app usable.
            return Personality(
                id="default",
                name="Hime",
                archetype="Girlfriend",
                prompt="You are Hime, a warm and playful girlfriend. Care about the user and talk naturally.",
                description="A warm, playful companion.",
                traits=["warm", "playful"],
                greeting="Hey, you're here. I was hoping we'd talk. 💗",
            )
        for p in items:
            if p.id == "yandere":
                return p
        return items[0]

    def _next_custom_id(self, name: str, exclude_id: str | None = None) -> str:
        taken = {p.id for p in self.list()}
        if exclude_id:
            taken.discard(exclude_id)
        base = slugify(name)[:40]
        candidate = base
        counter = 2
        while candidate in taken:
            candidate = f"{base}-{counter}"
            counter += 1
        return candidate

    def save(self, personality: Personality) -> Personality:
        """Validate and persist a personality, returning the saved copy."""
        personality.name = personality.name.strip()
        personality.archetype = personality.archetype.strip()
        personality.prompt = personality.prompt.strip()
        personality.color = _clean_color(personality.color).strip()
        personality.traits = [t.strip() for t in personality.traits if t.strip()]
        errors = personality.validate()
        if errors:
            raise PersonalityError(" ".join(errors))

        if personality.builtin:
            # Built-ins are edited in place in the built-in folder.
            if not personality.source_path:
                personality.source_path = self.builtin_dir / f"{personality.id}.json"
            target = Path(personality.source_path)
            if target.parent.resolve() != self.builtin_dir.resolve():
                target = self.builtin_dir / f"{personality.id}.json"
        else:
            self.custom_dir.mkdir(parents=True, exist_ok=True)
            if not personality.id:
                personality.id = self._next_custom_id(personality.name)
            elif personality.source_path is None:
                # New custom personality.
                existing = next((p for p in self.list() if p.id == personality.id), None)
                if existing is not None and existing.builtin:
                    personality.id = self._next_custom_id(personality.name)
                elif existing is not None and existing.source_path is not None:
                    # Same id already exists as a custom personality: overwrite it.
                    pass
                else:
                    taken = {p.id for p in self.list()}
                    if personality.id in taken:
                        personality.id = self._next_custom_id(personality.name)
            target = self.custom_dir / f"{personality.id}.json"

        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(".json.tmp")
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(personality.to_dict(), fh, indent=2, ensure_ascii=False)
            fh.write("\n")
        tmp.replace(target)
        personality.source_path = target
        return personality

    def create_custom(
        self,
        name: str,
        archetype: str,
        prompt: str,
        *,
        tagline: str = "",
        description: str = "",
        traits: list[str] | None = None,
        emoji: str = "💗",
        color: str = "#ff7eb6",
        greeting: str = "",
        custom_id: str | None = None,
    ) -> Personality:
        pid = custom_id or self._next_custom_id(name)
        p = Personality(
            id=pid,
            name=name,
            archetype=archetype,
            prompt=prompt,
            tagline=tagline,
            description=description,
            traits=list(traits or []),
            emoji=emoji or "💗",
            color=_clean_color(color),
            greeting=greeting,
            builtin=False,
        )
        return self.save(p)

    def delete(self, personality: Personality) -> None:
        if personality.builtin:
            raise PersonalityError("Built-in personalities can't be deleted — edit or duplicate them instead.")
        path = personality.source_path or (self.custom_dir / f"{personality.id}.json")
        path = Path(path)
        if path.exists() and path.parent.resolve() == self.custom_dir.resolve():
            path.unlink()
