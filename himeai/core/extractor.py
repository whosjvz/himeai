"""Automatic memory extraction.

Two layers:
1. Fast offline heuristics (always available, no model needed).
2. Optional LLM extraction sanitised by `normalize_smart_candidates`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from .memory import CATEGORIES


@dataclass
class MemoryCandidate:
    category: str
    content: str
    key: str = ""
    importance: int = 3
    source: str = "auto"


_STATE_WORDS = {
    "tired", "sad", "happy", "hungry", "sleepy", "bored", "busy", "fine", "okay", "ok",
    "good", "great", "sorry", "here", "back", "ready", "home", "done", "sick", "ill",
    "stressed", "anxious", "excited", "nervous", "scared", "angry", "mad", "lonely",
    "curious", "confused", "sure", "afraid", "worried", "exhausted", "drunk", "cold",
    "hot", "awake", "alive", "dead", "free", "late", "young", "old", "new", "single",
    "taken", "going", "gonna", "trying", "just", "really", "very", "so", "not", "still",
    "also", "always", "never", "currently", "bit", "little", "huge", "big", "massive",
    "kind", "sorta", "kinda", "pretty", "quite", "super", "too", "almost", "about",
    "grateful", "thankful", "glad", "proud", "worried", "upset", "down", "low", "high",
    "off", "on", "in", "out", "up", "all", "over", "through", "with", "without", "not",
}

_NAME_STOP = {
    "a", "an", "the", "from", "in", "at", "on", "with", "here", "there", "back", "later",
    "soon", "now", "again", "tomorrow", "tonight", "today", "maybe", "please", "something",
    "anything", "nothing", "sure", "not", "so", "very", "really", "just", "also", "still",
    "always", "never", "too", "gonna", "going", "trying", "thinking", "feeling", "looking",
    "sorry", "good", "fine", "okay", "ok", "great", "tired", "sad", "happy", "single",
    "taken", "done", "ready", "home", "busy", "free", "late", "early", "bored", "sleepy",
    "hungry", "stressed", "excited", "nervous", "scared", "angry", "curious", "confused",
    "afraid", "worried", "alive", "dead", "human", "me", "you", "him", "her", "them",
    "this", "that", "it", "what", "who", "when", "where", "why", "how", "if", "or", "and",
    "but", "because", "though", "although", "while", "when", "gonna", "wanna", "gotta",
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    "january", "february", "march", "april", "may", "june", "july", "august", "september",
    "october", "november", "december", "god", "gosh", "darn", "heck", "crap", "bored",
}

_OBJECT_SKIP = {
    "it", "that", "this", "them", "him", "her", "you", "u", "ya", "everything", "anything",
    "nothing", "stuff", "things", "that too", "this too", "it too", "that a lot", "it a lot",
    "you so much", "you too", "you a lot", "you very much", "when i", "how it feels",
    "that so much", "this so much", "it so much", "that as well", "it as well",
}

_OBJECT_STOP_WORDS = re.compile(
    r"\s+(?:but|because|although|though|since|so that|so)\s+", re.IGNORECASE
)
_OBJECT_STOP_I = re.compile(
    r"\s+and\s+(?:i|i'm|im|my|you|we|he|she|they|it)\b", re.IGNORECASE
)
_FILLER_END = re.compile(
    r"(?:(?:^|\s+)(?:a lot|so much|too much|very much|as well|too|lately|nowadays|right now|"
    r"sometimes|a bit|a little|honestly|actually|tbh|for real|more than anything|"
    r"in my free time|on weekends|on the weekends|every day|every weekend|after work|"
    r"after school|these days))+$",
    re.IGNORECASE,
)
_TRAILING_PUNCT = " \t\r\n.,!?;:~…\"'"
_MONTHS = (
    "january", "february", "march", "april", "may", "june", "july", "august",
    "september", "october", "november", "december", "jan", "feb", "mar", "apr",
    "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec",
)

_HOBBY_VERBS = {
    "play": "playing", "code": "coding", "program": "programming", "draw": "drawing",
    "paint": "painting", "write": "writing", "read": "reading", "sing": "singing",
    "cook": "cooking", "bake": "baking", "gym": "going to the gym",
    "lift": "lifting weights", "run": "running", "swim": "swimming", "hike": "hiking",
    "travel": "traveling", "build": "building", "make": "making", "collect": "collecting",
    "watch": "watching", "listen to": "listening to",
}
_INTRANSITIVE_HOBBIES = {"code", "program", "draw", "paint", "write", "read", "sing", "cook", "bake", "run", "swim", "hike", "travel"}
_ANIMALS = (
    "dog|cat|pet|bird|rabbit|bunny|hamster|fish|turtle|parrot|snake|lizard|horse|puppy|kitten"
)
_RELATIONS = (
    "girlfriend|boyfriend|partner|wife|husband|best friend|friend|mom|mother|dad|father|"
    "sister|brother|roommate|coworker|boss|teacher|son|daughter|kid|child"
)
_FAVORITE_THINGS = (
    "food|drink|color|colour|music|band|artist|singer|movie|film|show|anime|game|book|"
    "hobby|animal|pet|season|weather|place|city|country|sport|team|subject|song|snack|"
    "dessert|flower|smell|scent|number|day|holiday|drink|fruit|ice cream|character"
)


def _sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?。！？])\s+|\n+", (text or "").strip())
    return [p.strip() for p in parts if p.strip()]


def _clean_obj(raw: str) -> str:
    obj = (raw or "").strip().strip(_TRAILING_PUNCT)
    obj = _OBJECT_STOP_WORDS.split(obj, maxsplit=1)[0]
    obj = _OBJECT_STOP_I.split(obj, maxsplit=1)[0]
    obj = obj.strip().strip(_TRAILING_PUNCT)
    prev = None
    while prev != obj:
        prev = obj
        obj = _FILLER_END.sub("", obj).strip().strip(_TRAILING_PUNCT)
    obj = obj.strip(_TRAILING_PUNCT)
    obj = re.sub(r"\s+", " ", obj)
    if len(obj) > 90:
        obj = obj[:87].rstrip() + "…"
    return obj


def _proper(word: str) -> str:
    if not word:
        return word
    return word[0].upper() + word[1:]


def _has_you(obj: str) -> bool:
    return bool(re.search(r"\b(?:you|your|yours|yourself|u|ur|ya)\b", obj.lower()))


def _dedupe(candidates: list[MemoryCandidate]) -> list[MemoryCandidate]:
    seen: set[tuple[str, str]] = set()
    result: list[MemoryCandidate] = []
    for c in candidates:
        k = (c.category, c.content.lower())
        if k in seen:
            continue
        seen.add(k)
        result.append(c)
    return result


def extract_heuristics(text: str) -> list[MemoryCandidate]:
    """Extract durable facts from the user's message using offline patterns."""
    out: list[MemoryCandidate] = []
    for sentence in _sentences(text):
        low = sentence.lower()

        def add(category: str, content: str, key: str = "", importance: int = 3) -> None:
            if category not in CATEGORIES:
                category = "fact"
            out.append(MemoryCandidate(category, content, key=key, importance=importance, source="heuristic"))

        # ---------------------------------------------------------------- names
        for m in re.finditer(r"\bmy name(?:'s| is)\s+([A-Za-z][A-Za-z'\-]{1,24})", sentence, re.IGNORECASE):
            name = _proper(m.group(1))
            if name.lower() not in _NAME_STOP:
                add("identity", f"The user's name is {name}.", "name", 5)
        for m in re.finditer(
            r"\b(?:you can |you may |please |just )?call me\s+([A-Za-z][A-Za-z'\-]{1,24})",
            sentence,
            re.IGNORECASE,
        ):
            nick = m.group(1)
            prefix = sentence[max(0, m.start() - 20):m.start()]
            if re.search(r"(?:you|u|don't|do not|never|not)\s+$", prefix, re.IGNORECASE):
                continue
            if nick.lower() not in _NAME_STOP:
                add("identity", f"The user likes to be called {_proper(nick)}.", "nickname", 4)
        for m in re.finditer(r"\bI(?:'m| am)\s+([A-Z][a-zA-Z'\-]{1,20})\b", sentence):
            name = m.group(1)
            if name.lower() not in _NAME_STOP:
                add("identity", f"The user's name is {name}.", "name", 5)

        # --------------------------------------------------------------- pets (named)
        pet_named = False
        for m in re.finditer(
            rf"\bI (?:have|got|adopted|own)\s+(?:a |an |my |one |two |three )?({_ANIMALS})\s+"
            r"(?:named|called)\s+([A-Za-z][A-Za-z'\-]{1,20})",
            sentence,
            re.IGNORECASE,
        ):
            pet_named = True
            animal = m.group(1).lower()
            pet_name = _proper(m.group(2))
            add("fact", f"The user has a {animal} named {pet_name}.", "pet", 4)
        for m in re.finditer(
            rf"\bmy ({_ANIMALS})(?:'s name is| is named| is called| name's)\s+([A-Za-z][A-Za-z'\-]{{1,20}})",
            sentence,
            re.IGNORECASE,
        ):
            pet_named = True
            animal = m.group(1).lower()
            pet_name = _proper(m.group(2))
            add("fact", f"The user's {animal} is named {pet_name}.", f"{animal}_name", 4)
        if not pet_named:
            for m in re.finditer(
                rf"\bI (?:have|got|adopted|own)\s+(?:a |an |my |one |two |three )?({_ANIMALS})\b",
                sentence,
                re.IGNORECASE,
            ):
                animal = m.group(1).lower()
                add("fact", f"The user has a {animal}.", "pet", 4)

        # ------------------------------------------------------------ relationships
        for m in re.finditer(
            rf"\bmy ({_RELATIONS})(?:'s name is| is named| is called| name's)\s+([A-Za-z][A-Za-z'\-]{{1,20}})",
            sentence,
            re.IGNORECASE,
        ):
            rel = m.group(1).lower()
            name = _proper(m.group(2))
            add("relationship", f"The user's {rel} is named {name}.", "", 3)
        for m in re.finditer(
            rf"\bI (?:have|got)\s+(?:a |an |one |two |three )?({_RELATIONS})\b",
            sentence,
            re.IGNORECASE,
        ):
            rel = m.group(1).lower()
            add("relationship", f"The user has a {rel}.", "", 4)
        for m in re.finditer(
            r"\byou(?:'re| are)\s+my\s+(girlfriend|partner|wife|girl|love|everything|favorite person|favourite person)\b",
            sentence,
            re.IGNORECASE,
        ):
            rel = m.group(1).lower()
            add("relationship", f"The user calls you their {rel}.", "user_calls_you", 4)
        if re.search(r"\bi (?:really |just )?(?:love|adore) you\b", low):
            add("relationship", "The user has told you they love you.", "", 3)
        for m in re.finditer(
            r"\bour (anniversary|first date|date)\s+(?:is|was)\s+(.+)", sentence, re.IGNORECASE
        ):
            val = _clean_obj(m.group(2))
            if val:
                add("relationship", f"The user's {m.group(1).lower()} with you is {val}.", "anniversary", 4)

        # -------------------------------------------------- favorite / birthday
        for m in re.finditer(
            r"\bmy favou?rite\s+([a-z][a-z /]{0,24}?)\s+(?:is|are)\s+(.+)", sentence, re.IGNORECASE
        ):
            thing = re.sub(r"\s+", " ", m.group(1).strip().lower())
            val = _clean_obj(m.group(2))
            if val and not _has_you(val):
                key = "favorite_" + re.sub(r"[^a-z0-9]+", "_", thing).strip("_")[:24]
                add("preference", f"The user's favorite {thing} is {val}.", key, 3)
        for m in re.finditer(r"\bmy birthday(?:'s| is| was)?\s+(.+)", sentence, re.IGNORECASE):
            val = _clean_obj(m.group(1))
            if val and (re.search(r"\d", val) or any(month in val.lower() for month in _MONTHS)):
                add("event", f"The user's birthday is {val}.", "birthday", 4)

        # ----------------------------------------------------- likes / dislikes
        pref_you = re.compile(
            r"\bi (?:really |absolutely |kinda |kind of |totally |just |also )?"
            r"(?:like|love|adore|enjoy|prefer)\s+(it\s+when you .+|when you .+)",
            re.IGNORECASE,
        )
        for m in pref_you.finditer(sentence):
            raw = m.group(1).strip()
            if raw.lower().startswith("when you"):
                raw = "it " + raw
            obj = _clean_obj(raw)
            if len(obj) > 9:
                add("preference", f"The user likes {obj}.", "", 4)

        dislike_you = re.compile(
            r"\bi (?:really |absolutely |totally |just )?(?:hate|despise|dislike|"
            r"(?:don't|do not|cannot|can't|can not)\s+(?:really\s+)?(?:like|enjoy|stand|love))\s+"
            r"(it\s+when you .+|when you .+)",
            re.IGNORECASE,
        )
        for m in dislike_you.finditer(sentence):
            raw = m.group(1).strip()
            if raw.lower().startswith("when you"):
                raw = "it " + raw
            obj = _clean_obj(raw)
            if len(obj) > 9:
                add("preference", f"The user dislikes {obj}.", "", 4)

        if not dislike_you.search(sentence):
            dislike_re = re.compile(
                r"\bi (?:really |absolutely |totally |just )?(?:hate|despise|loathe|dislike|"
                r"(?:don't|do not|cannot|can't|can not)\s+(?:really\s+)?(?:like|enjoy|stand|love))\s+(.+)",
                re.IGNORECASE,
            )
            for m in dislike_re.finditer(sentence):
                raw_obj = m.group(1).strip()
                if raw_obj.lower().startswith(("it when you", "when you")):
                    continue
                obj = _clean_obj(raw_obj)
                if _valid_obj(obj):
                    add("preference", f"The user dislikes {obj}.", "", 3)

        if not pref_you.search(sentence):
            like_re = re.compile(
                r"\bi (?:really |absolutely |kinda |kind of |totally |just |also )?"
                r"(?:like|love|enjoy|adore)\s+(.+)",
                re.IGNORECASE,
            )
            for m in like_re.finditer(sentence):
                raw_obj = m.group(1).strip()
                if raw_obj.lower().startswith(("it when you", "when you")):
                    continue
                obj = _clean_obj(raw_obj)
                if _valid_obj(obj):
                    add("interest", f"The user likes {obj}.", "", 3)
            into_re = re.compile(
                r"\bi(?:'m| am) (?:really |super |kinda )?(?:into|obsessed with)\s+(.+)", re.IGNORECASE
            )
            for m in into_re.finditer(sentence):
                obj = _clean_obj(m.group(1))
                if _valid_obj(obj):
                    add("interest", f"The user likes {obj}.", "", 3)
            prefer_re = re.compile(r"\bi (?:really )?(?:prefer|would rather)\s+(.+)", re.IGNORECASE)
            for m in prefer_re.finditer(sentence):
                obj = _clean_obj(m.group(1))
                if _valid_obj(obj):
                    add("preference", f"The user prefers {obj}.", "", 3)
            # "don't call me X" style boundaries
            for m in re.finditer(r"\b(?:please\s+)?(?:don't|do not|never)\s+call me\s+(.+)", sentence, re.IGNORECASE):
                obj = _clean_obj(m.group(1))
                if obj and len(obj) <= 40 and not _has_you(obj):
                    add("preference", f"The user does not want to be called {obj}.", "no_nickname", 4)

        # ------------------------------------------------------------- hobbies
        hobby_re = re.compile(
            r"\bi (?:usually |often |sometimes |really |also |mostly )?"
            r"(play|program|code|draw|paint|write|read|sing|cook|bake|gym|lift|run|swim|hike|"
            r"travel|build|make|collect|watch|listen to)\b\s*(.*)",
            re.IGNORECASE,
        )
        for m in hobby_re.finditer(sentence):
            verb = m.group(1).lower()
            obj = _clean_obj(m.group(2))
            if not obj and verb not in _INTRANSITIVE_HOBBIES:
                continue
            if obj and (_has_you(obj) or obj.lower().startswith(("with you", "at you"))):
                continue
            verb_ing = _HOBBY_VERBS.get(verb)
            if not verb_ing:
                continue
            if verb == "listen to":
                phrase = f"{verb_ing} {obj}".strip()
            else:
                phrase = f"{verb_ing} {obj}".strip()
            add("hobby", f"The user enjoys {phrase}.", "", 3)

        # ---------------------------------------------------------------- facts
        for m in re.finditer(r"\bi work\s+(as|at|for|in)\s+(.+)", sentence, re.IGNORECASE):
            obj = _clean_obj(m.group(2))
            if obj:
                add("fact", f"The user works {m.group(1).lower()} {obj}.", "work", 4)
        for m in re.finditer(r"\bi (?:study|major in)\s+(.+)", sentence, re.IGNORECASE):
            obj = _clean_obj(m.group(1))
            if obj and not _has_you(obj):
                add("fact", f"The user studies {obj}.", "study", 4)
        for m in re.finditer(r"\bi(?:'m| am) studying\s+(.+)", sentence, re.IGNORECASE):
            obj = _clean_obj(m.group(1))
            if obj and not _has_you(obj):
                add("fact", f"The user is studying {obj}.", "study", 4)
        for m in re.finditer(r"\bi live in\s+(.+)", sentence, re.IGNORECASE):
            obj = _clean_obj(m.group(1))
            if obj:
                add("fact", f"The user lives in {obj}.", "location", 4)
        for m in re.finditer(r"\bi(?:'m| am) from\s+([A-Z][\w'\- ]{1,30})", sentence, re.IGNORECASE):
            obj = _clean_obj(m.group(1))
            if obj:
                add("fact", f"The user is from {obj}.", "origin", 3)
        for m in re.finditer(r"\bi(?:'m| am)\s+(?:currently\s+)?(?:a|an)\s+(.+)", sentence, re.IGNORECASE):
            obj = _clean_obj(m.group(1))
            if obj:
                first = obj.split()[0].lower().strip(".,!?")
                if first not in _STATE_WORDS and first not in _NAME_STOP and len(first) > 1:
                    article = "an" if obj[0].lower() in "aeiou" else "a"
                    add("fact", f"The user is {article} {obj}.", "role", 3)
        for m in re.finditer(
            r"\bi (started|got)\s+(?:a |an |my )?(new )?"
            r"(job|car|apartment|house|promotion|internship|degree|project|gig)"
            r"(?:\s+(at|in|with)\s+(.+))?",
            sentence,
            re.IGNORECASE,
        ):
            thing = m.group(3).lower()
            prep = m.group(4).lower() if m.group(4) else ""
            tail = _clean_obj(m.group(5)) if m.group(5) else ""
            desc = f"The user {m.group(1).lower()} a new {thing}"
            if prep and tail:
                desc += f" {prep} {tail}"
            add("event", desc + ".", "", 4)
        for m in re.finditer(r"\bi(?:'m| am) moving to\s+(.+)", sentence, re.IGNORECASE):
            obj = _clean_obj(m.group(1))
            if obj:
                add("event", f"The user is moving to {obj}.", "moving", 4)

    return _dedupe(out)


def _valid_obj(obj: str) -> bool:
    if not obj or len(obj) < 2 or len(obj) > 90:
        return False
    low = obj.lower().strip(_TRAILING_PUNCT)
    if low in _OBJECT_SKIP or low.startswith(("it when", "that when", "when you", "this when")):
        return False
    if _has_you(low):
        return False
    if not re.search(r"[A-Za-z0-9\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]", low):
        return False
    return True


# --------------------------------------------------------------------------- LLM layer

_NORMALIZE_RULES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"^i\s+am\b", re.I), "The user is"),
    (re.compile(r"^i['’]m\b", re.I), "The user is"),
    (re.compile(r"^im\b", re.I), "The user is"),
    (re.compile(r"^i['’]ve\s+got\b", re.I), "The user has"),
    (re.compile(r"^i['’]ve\b", re.I), "The user has"),
    (re.compile(r"^i\s+have\b", re.I), "The user has"),
    (re.compile(r"^i\s+like\b", re.I), "The user likes"),
    (re.compile(r"^i\s+love\b", re.I), "The user loves"),
    (re.compile(r"^i\s+enjoy\b", re.I), "The user enjoys"),
    (re.compile(r"^i\s+prefer\b", re.I), "The user prefers"),
    (re.compile(r"^i\s+dislike\b", re.I), "The user dislikes"),
    (re.compile(r"^i\s+hate\b", re.I), "The user hates"),
    (re.compile(r"^i\s+live\b", re.I), "The user lives"),
    (re.compile(r"^i\s+work\b", re.I), "The user works"),
    (re.compile(r"^i\s+study\b", re.I), "The user studies"),
    (re.compile(r"^i\s+play\b", re.I), "The user plays"),
    (re.compile(r"^i\s+want\b", re.I), "The user wants"),
    (re.compile(r"^i\s+['’]?m\s+into\b", re.I), "The user is into"),
    (re.compile(r"^i\s+am\s+into\b", re.I), "The user is into"),
    (re.compile(r"^my\b", re.I), "The user's"),
    (re.compile(r"^they['’]re\b", re.I), "The user is"),
    (re.compile(r"^they\s+are\b", re.I), "The user is"),
    (re.compile(r"^they\s+have\b", re.I), "The user has"),
    (re.compile(r"^they\s+like\b", re.I), "The user likes"),
    (re.compile(r"^they\s+love\b", re.I), "The user loves"),
    (re.compile(r"^they\s+enjoy\b", re.I), "The user enjoys"),
    (re.compile(r"^they\s+prefer\b", re.I), "The user prefers"),
    (re.compile(r"^they\s+live\b", re.I), "The user lives"),
    (re.compile(r"^they\s+work\b", re.I), "The user works"),
    (re.compile(r"^they\s+study\b", re.I), "The user studies"),
    (re.compile(r"^they\s+play\b", re.I), "The user plays"),
    (re.compile(r"^they\s+want\b", re.I), "The user wants"),
    (re.compile(r"^they\b", re.I), "The user"),
    (re.compile(r"^user\b", re.I), "The user"),
    (re.compile(r"^likes\b", re.I), "The user likes"),
    (re.compile(r"^loves\b", re.I), "The user loves"),
    (re.compile(r"^enjoys\b", re.I), "The user enjoys"),
    (re.compile(r"^prefers\b", re.I), "The user prefers"),
    (re.compile(r"^lives\b", re.I), "The user lives"),
    (re.compile(r"^works\b", re.I), "The user works"),
    (re.compile(r"^has\b", re.I), "The user has"),
    (re.compile(r"^is\b", re.I), "The user is"),
    (re.compile(r"^name\s+is\b", re.I), "The user's name is"),
]


def normalize_memory_sentence(text: str) -> str | None:
    """Turn a model-written memory into a standalone sentence about the user."""
    s = re.sub(r"^[\s\-\*\d\.\)]+", "", str(text or "")).strip()
    s = s.strip("\"'` ")
    s = re.sub(r"\s+", " ", s)
    if not s or len(s) < 6:
        return None
    if "?" in s:
        return None
    for pattern, replacement in _NORMALIZE_RULES:
        if pattern.search(s):
            if pattern.pattern.startswith("^my"):
                s = pattern.sub(replacement, s, count=1)
            else:
                s = pattern.sub(replacement, s, count=1)
            break
    if s.lower().startswith(("their ", "his ", "her ")):
        s = "The user's " + s.split(" ", 1)[1]
    if not s.lower().startswith(("the user", "their")):
        return None
    s = s[0].upper() + s[1:]
    if s.endswith("…"):
        s = s[:-1].rstrip()
    if not s.endswith((".", "!", "?")):
        s += "."
    if len(s) > 220:
        return None
    return s


def normalize_smart_candidates(raw_items: Any) -> list[MemoryCandidate]:
    """Validate and normalise JSON items returned by the LLM extractor."""
    if isinstance(raw_items, dict):
        raw_items = raw_items.get("memories") or raw_items.get("items") or []
    if not isinstance(raw_items, list):
        return []
    result: list[MemoryCandidate] = []
    seen: set[str] = set()
    for item in raw_items[:5]:
        if not isinstance(item, dict):
            continue
        content = normalize_memory_sentence(item.get("content") or item.get("memory") or "")
        if not content:
            continue
        key_low = content.lower()
        if key_low in seen:
            continue
        seen.add(key_low)
        category = str(item.get("category") or "fact").strip().lower()
        if category not in CATEGORIES:
            category = "fact"
        key = re.sub(r"[^a-z0-9_]+", "_", str(item.get("key") or "").strip().lower()).strip("_")[:40]
        try:
            importance = max(1, min(5, int(item.get("importance") or 3)))
        except (TypeError, ValueError):
            importance = 3
        result.append(MemoryCandidate(category, content, key=key, importance=importance, source="smart"))
    return result
