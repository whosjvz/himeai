"""Chat widgets: rich message cards, typing indicator, notices, error panels."""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING

from rich.panel import Panel
from rich.text import Text
from textual.containers import VerticalScroll
from textual.widgets import Static

if TYPE_CHECKING:
    from ..core.personality import Personality


def format_clock(stamp: str | None) -> str:
    if not stamp:
        return datetime.now().strftime("%H:%M")
    try:
        return datetime.strptime(stamp[:19], "%Y-%m-%d %H:%M:%S").strftime("%H:%M")
    except (ValueError, TypeError):
        return ""


class MessageCard(Static):
    """A colored chat bubble. Assistant cards stream text in place."""

    def __init__(
        self,
        role: str,
        text: str,
        *,
        speaker: str,
        color: str,
        emoji: str = "",
        timestamp: str = "",
        streaming: bool = False,
    ) -> None:
        self.role = role
        self.body_text = text
        self.speaker = speaker
        self.color = color
        self.emoji = emoji
        self.timestamp = timestamp
        self.streaming = streaming
        super().__init__(self._renderable(), classes=f"msg-card msg-{role}", expand=True)

    def _renderable(self) -> Panel:
        header = Text()
        if self.emoji:
            header.append(f"{self.emoji} ")
        header.append(self.speaker, style=f"bold {self.color}")
        clock = format_clock(self.timestamp)
        if clock:
            header.append(f"  {clock}", style="dim")

        if self.role == "assistant":
            border = self.color
            body_style = "#f3effb"
        else:
            border = "#4f5f86"
            body_style = "#edf1ff"

        shown = self.body_text
        if self.streaming:
            shown = shown + (" ▍" if shown else "…")
        body = Text(shown, style=body_style)
        return Panel(
            body,
            title=header,
            title_align="left",
            border_style=border,
            padding=(0, 1),
            highlight=True,
        )

    def append_chunk(self, chunk: str) -> None:
        self.body_text += chunk
        self.streaming = True
        self.update(self._renderable())

    def finish(self, text: str | None = None) -> None:
        if text is not None:
            self.body_text = text
        self.streaming = False
        self.update(self._renderable())


class TypingCard(Static):
    """Animated 'Yuki is typing...' bubble shown while waiting for the first token."""

    def __init__(self, personality: "Personality") -> None:
        self.personality = personality
        self._step = 0
        self._timer = None
        super().__init__(self._renderable(), classes="msg-card msg-typing", expand=True)

    def on_mount(self) -> None:
        self._timer = self.set_interval(0.4, self._tick)

    def on_unmount(self) -> None:
        if self._timer is not None:
            self._timer.stop()
            self._timer = None

    def _tick(self) -> None:
        self._step = (self._step + 1) % 4
        self.update(self._renderable())

    def _renderable(self) -> Panel:
        color = self.personality.color
        title = Text()
        title.append(f"{self.personality.emoji} ")
        title.append(self.personality.name, style=f"bold {color}")
        title.append("  typing", style="dim")
        dots = "•" * self._step if self._step else "·"
        body = Text(dots, style=f"bold {color}")
        return Panel(body, title=title, title_align="left", border_style=color, padding=(0, 1))


class ChatView(VerticalScroll):
    """Scrolling conversation area."""

    def scroll_to_end(self) -> None:
        self.call_after_refresh(self.scroll_end, animate=False)

    async def add_user(self, text: str, timestamp: str = "") -> MessageCard:
        card = MessageCard(
            "user", text, speaker="You", color="#9db8ff", timestamp=timestamp
        )
        await self.mount(card)
        self.scroll_to_end()
        return card

    async def add_assistant(
        self,
        text: str,
        personality: "Personality",
        timestamp: str = "",
        streaming: bool = False,
    ) -> MessageCard:
        card = MessageCard(
            "assistant",
            text,
            speaker=personality.name,
            color=personality.color,
            emoji=personality.emoji,
            timestamp=timestamp,
            streaming=streaming,
        )
        await self.mount(card)
        self.scroll_to_end()
        return card

    async def add_typing(self, personality: "Personality") -> TypingCard:
        card = TypingCard(personality)
        await self.mount(card)
        self.scroll_to_end()
        return card

    async def add_notice(self, text: str) -> Static:
        notice = Static(Text(f"— {text} —", style="italic #978ab2"), classes="notice", expand=True)
        await self.mount(notice)
        self.scroll_to_end()
        return notice

    async def add_error(self, text: str) -> Static:
        panel = Panel(
            Text(text, style="#ffe2d8"),
            title=Text("⚠  something went wrong", style="bold #ff9d80"),
            title_align="left",
            border_style="#ff8f6b",
            padding=(0, 1),
        )
        widget = Static(panel, classes="notice-error", expand=True)
        await self.mount(widget)
        self.scroll_to_end()
        return widget

    async def clear_cards(self) -> None:
        await self.remove_children()
