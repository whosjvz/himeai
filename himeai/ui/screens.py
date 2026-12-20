"""Modal screens for HimeAI: help, personalities, models, memories, history, settings."""

from __future__ import annotations

import re
from typing import Any

from rich.text import Text
from textual import on, work
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import (
    Button,
    DataTable,
    Input,
    OptionList,
    Select,
    Static,
    Switch,
    TextArea,
)
from textual.widgets.option_list import Option

from ..config import Settings, normalize_host
from ..core.memory import CATEGORIES, Memory, MemoryStore, parse_time
from ..core.ollama_client import OllamaClient, OllamaError, model_matches
from ..core.personality import Personality, PersonalityError, PersonalityManager

HELP_MARKUP = """[bold #f3d9ff]Chatting[/]
Type a message and press [bold]Enter[/]. Replies stream from your local Ollama model.

[bold #f3d9ff]Commands[/]
[bold #c9a6ff]/help[/]         Show this help
[bold #c9a6ff]/personality[/]  Choose, create, edit or duplicate a girlfriend
[bold #c9a6ff]/models[/]       List installed models, switch model, or pull a new one
[bold #c9a6ff]/model[/]        Same as /models — pick or download a model
[bold #c9a6ff]/memory[/]       View, add, edit or delete saved memories
[bold #c9a6ff]/clear[/]        Start a fresh chat (memories are kept)
[bold #c9a6ff]/history[/]      Reopen or delete past conversations
[bold #c9a6ff]/settings[/]     Temperature, context size, reply length, memory options
[bold #c9a6ff]/exit[/]         Leave HimeAI

[bold #f3d9ff]Good to know[/]
• Everything runs locally through Ollama — no API keys, no cloud.
• Pick models up to 2B parameters for smooth CPU chat. Recommended: qwen3:1.7b.
• Memories save automatically; manage them any time with /memory.
• Esc closes a dialog. Ctrl+Q quits the app."""


def format_bytes(value: float | int | None) -> str:
    if not value:
        return "0 B"
    size = float(value)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024 or unit == "TB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} TB"


def select_with_current(options: list[tuple[str, int]], current: int) -> list[tuple[str, int]]:
    if any(value == current for _, value in options):
        return options
    merged = options + [(f"{current} (current)", current)]
    merged.sort(key=lambda item: item[1])
    return merged


class BaseModal(ModalScreen):
    """Modal that closes on Escape unless a subclass overrides close_modal.

    Subclasses do their initial widget queries in `_after_mount`, which runs once
    the composed children are actually mounted (on_mount can fire before that).
    """

    BINDINGS = [Binding("escape", "close_modal", "Close", show=False)]
    ready: bool = False

    def on_mount(self) -> None:
        self.call_after_refresh(self._finish_mount)

    def _finish_mount(self) -> None:
        if not self.is_mounted:
            return
        self._after_mount()
        self.ready = True

    def _after_mount(self) -> None:
        pass

    def action_close_modal(self) -> None:
        self.dismiss(None)


# --------------------------------------------------------------------------- help
class HelpScreen(BaseModal):
    def compose(self) -> ComposeResult:
        with Vertical(classes="dialog dialog-narrow dialog-help"):
            yield Static("✦  HimeAI — Help", classes="modal-title")
            with VerticalScroll(classes="form-scroll"):
                yield Static(HELP_MARKUP, classes="help-body")
            with Horizontal(classes="button-row"):
                yield Button("Close", id="close", variant="primary", compact=True)

    @on(Button.Pressed, "#close")
    def _close(self) -> None:
        self.dismiss(None)


# ------------------------------------------------------------------------ confirm
class ConfirmScreen(BaseModal):
    def __init__(
        self,
        title: str,
        message: str,
        *,
        confirm_label: str = "Delete",
        danger: bool = True,
    ) -> None:
        super().__init__()
        self._title = title
        self._message = message
        self._confirm_label = confirm_label
        self._danger = danger

    def compose(self) -> ComposeResult:
        with Vertical(classes="dialog dialog-confirm"):
            yield Static(self._title, classes="modal-title")
            yield Static(self._message, classes="confirm-body")
            with Horizontal(classes="button-row"):
                yield Button("Cancel", id="cancel", compact=True)
                yield Button(
                    self._confirm_label,
                    id="confirm",
                    variant="error" if self._danger else "primary",
                    compact=True,
                )

    @on(Button.Pressed, "#cancel")
    def _cancel(self) -> None:
        self.dismiss(None)

    @on(Button.Pressed, "#confirm")
    def _confirm(self) -> None:
        self.dismiss(True)


# ---------------------------------------------------------------------- personality edit
class PersonalityEditScreen(BaseModal):
    def __init__(
        self,
        manager: PersonalityManager,
        personality: Personality | None = None,
        *,
        duplicate: bool = False,
    ) -> None:
        super().__init__()
        self.manager = manager
        self.original = personality
        self.is_new = personality is None or duplicate
        self.is_duplicate = duplicate

        if personality is None:
            self.seed = Personality(id="", name="", archetype="", prompt="", emoji="💗", color="#ff7eb6")
            self._title = "Create a new girlfriend"
            self._subtitle = (
                "Give her a name, an archetype and a detailed system prompt. "
                "Name, archetype and prompt are required — everything else is optional."
            )
        elif duplicate:
            self.seed = Personality(
                id="",
                name=f"{personality.name} Copy",
                archetype=personality.archetype,
                prompt=personality.prompt,
                tagline=personality.tagline,
                description=personality.description,
                traits=list(personality.traits),
                emoji=personality.emoji,
                color=personality.color,
                greeting=personality.greeting,
                examples=[dict(e) for e in personality.examples],
                builtin=False,
            )
            self._title = f"Duplicate {personality.name}"
            self._subtitle = "This creates a new custom personality. The original stays untouched."
        else:
            self.seed = Personality(
                id=personality.id,
                name=personality.name,
                archetype=personality.archetype,
                prompt=personality.prompt,
                tagline=personality.tagline,
                description=personality.description,
                traits=list(personality.traits),
                emoji=personality.emoji,
                color=personality.color,
                greeting=personality.greeting,
                examples=[dict(e) for e in personality.examples],
                builtin=personality.builtin,
                source_path=personality.source_path,
            )
            if personality.builtin:
                self._title = f"Edit built-in preset · {personality.name}"
                self._subtitle = (
                    "Saving updates this built-in preset in place. Use Duplicate instead if you "
                    "want to keep the original untouched."
                )
            else:
                self._title = f"Edit {personality.name}"
                self._subtitle = "Changes apply to your next reply."

    def compose(self) -> ComposeResult:
        s = self.seed
        with Vertical(classes="dialog dialog-tall"):
            yield Static(self._title, classes="modal-title")
            yield Static(self._subtitle, classes="modal-subtitle")
            with VerticalScroll(classes="form-scroll"):
                yield Static("Name *", classes="field-label")
                yield Input(value=s.name, placeholder="e.g. Nova", id="p-name")
                with Horizontal(classes="field-row"):
                    with Vertical(classes="field-col"):
                        yield Static("Archetype / title *", classes="field-label")
                        yield Input(value=s.archetype, placeholder="e.g. Space Cadet", id="p-archetype")
                    with Vertical(classes="field-col field-col-small"):
                        yield Static("Emoji", classes="field-label")
                        yield Input(value=s.emoji, id="p-emoji", max_length=8)
                    with Vertical(classes="field-col field-col-small"):
                        yield Static("Theme color", classes="field-label")
                        yield Input(value=s.color, placeholder="#ff7eb6", id="p-color", max_length=7)
                yield Static("Tagline", classes="field-label")
                yield Input(value=s.tagline, placeholder="One line that sums her up", id="p-tagline")
                yield Static("Description", classes="field-label")
                yield TextArea(s.description, id="p-description", placeholder="What is she like?")
                yield Static("Traits (comma-separated)", classes="field-label")
                yield Input(
                    value=", ".join(s.traits),
                    placeholder="affectionate, curious, protective",
                    id="p-traits",
                )
                yield Static("Greeting message", classes="field-label")
                yield Input(
                    value=s.greeting,
                    placeholder="What she says when a new chat starts",
                    id="p-greeting",
                )
                yield Static("System prompt *", classes="field-label")
                yield TextArea(
                    s.prompt,
                    id="p-prompt",
                    placeholder=(
                        "You are ... Describe her personality, how she texts, what she likes, "
                        "how she shows affection, and any quirks. Give her a clear voice."
                    ),
                )
            yield Static("", id="p-error", classes="form-error")
            with Horizontal(classes="button-row"):
                yield Button("Cancel", id="cancel", compact=True)
                yield Button("Save", id="save", variant="primary", compact=True)

    def _after_mount(self) -> None:
        self.query_one("#p-name", Input).focus()

    def _value(self, selector: str) -> str:
        widget = self.query_one(selector)
        if isinstance(widget, TextArea):
            return str(widget.text or "").strip()
        value = getattr(widget, "value", "")
        return str(value or "").strip()

    @on(Button.Pressed, "#cancel")
    def _cancel(self) -> None:
        self.dismiss(None)

    @on(Button.Pressed, "#save")
    def _save(self) -> None:
        traits = [t.strip() for t in self._value("#p-traits").split(",") if t.strip()]
        p = Personality(
            id="",
            name=self._value("#p-name"),
            archetype=self._value("#p-archetype"),
            prompt=self._value("#p-prompt"),
            tagline=self._value("#p-tagline"),
            description=self._value("#p-description"),
            traits=traits,
            emoji=self._value("#p-emoji") or "💗",
            color=self._value("#p-color"),
            greeting=self._value("#p-greeting"),
            examples=[],
            builtin=False,
        )
        if self.is_new:
            if self.is_duplicate and self.original is not None:
                p.examples = [dict(e) for e in self.original.examples]
        elif self.original is not None:
            p.id = self.original.id
            p.builtin = self.original.builtin
            p.source_path = self.original.source_path
            p.examples = [dict(e) for e in self.original.examples]

        try:
            saved = self.manager.save(p)
        except PersonalityError as exc:
            self.query_one("#p-error", Static).update(str(exc))
            self.notify("Couldn't save — check the highlighted fields.", severity="error", timeout=3)
            return
        except OSError as exc:
            self.query_one("#p-error", Static).update(f"Couldn't write the file: {exc}")
            return
        self.dismiss(saved.id)


# --------------------------------------------------------------------------- personality
class PersonalityScreen(BaseModal):
    def __init__(self, manager: PersonalityManager, active_id: str | None) -> None:
        super().__init__()
        self.manager = manager
        self.active_id = active_id
        self.personalities: list[Personality] = []
        self.selected_id: str | None = None
        self._deleting: Personality | None = None

    def compose(self) -> ComposeResult:
        with Vertical(classes="dialog dialog-wide"):
            yield Static("Who do you want to talk to?", classes="modal-title")
            yield Static(
                "Every preset has her own voice, mood and way of showing affection.",
                classes="modal-subtitle",
            )
            with Horizontal(id="ps-content"):
                yield OptionList(id="ps-list")
                with VerticalScroll(id="ps-detail"):
                    yield Static("", id="ps-detail-text")
            with Horizontal(classes="button-row"):
                yield Button("Choose", id="choose", variant="primary", compact=True)
                yield Button("New", id="new", compact=True)
                yield Button("Edit", id="edit", compact=True)
                yield Button("Duplicate", id="duplicate", compact=True)
                yield Button("Delete", id="delete", variant="error", compact=True)
                yield Button("Close", id="close", compact=True)

    def _after_mount(self) -> None:
        self._reload(self.active_id)
        self.query_one("#ps-list", OptionList).focus()

    # ---------------------------------------------------------------- helpers
    @staticmethod
    def _option_label(p: Personality) -> Text:
        label = Text()
        label.append(f"{p.emoji}  ")
        label.append(p.name, style=f"bold {p.color}")
        label.append(f"  ·  {p.archetype}", style="#c4b6e2")
        if not p.builtin:
            label.append("  (custom)", style="italic #8f81ad")
        return label

    def _current(self) -> Personality | None:
        for p in self.personalities:
            if p.id == self.selected_id:
                return p
        return None

    def _by_id(self, pid: str | None) -> Personality | None:
        if not pid:
            return None
        for p in self.personalities:
            if p.id == pid:
                return p
        return None

    def _reload(self, select_id: str | None = None) -> None:
        previous = self.selected_id
        self.personalities = self.manager.list()
        option_list = self.query_one("#ps-list", OptionList)
        option_list.clear_options()
        for p in self.personalities:
            option_list.add_option(Option(self._option_label(p), id=p.id))

        ids = [p.id for p in self.personalities]
        if not ids:
            self.selected_id = None
            self.query_one("#ps-detail-text", Static).update(
                "No personalities found. Create one with the New button."
            )
            self._update_buttons()
            return
        if select_id and select_id in ids:
            target = select_id
        elif previous and previous in ids:
            target = previous
        elif self.active_id and self.active_id in ids:
            target = self.active_id
        else:
            target = ids[0]
        self.selected_id = target
        option_list.highlighted = ids.index(target)
        self._show(target)
        self._update_buttons()

    def _show(self, pid: str | None) -> None:
        p = self._by_id(pid)
        detail = self.query_one("#ps-detail-text", Static)
        if p is None:
            detail.update("")
            return
        body = Text()
        body.append(f"{p.emoji}  {p.name}\n", style=f"bold {p.color}")
        body.append(p.archetype, style="#e0d4f8")
        if p.tagline:
            body.append(f" — {p.tagline}", style="italic #b7a7d6")
        body.append("\n\n")
        body.append(p.description or "No description yet.", style="#ece6f8")
        body.append("\n\n")
        body.append("Traits  ", style="bold #a894cf")
        body.append(" · ".join(p.traits) if p.traits else "—", style="#d8cdf0")
        body.append("\n\n")
        body.append("First words  ", style="bold #a894cf")
        body.append(f"“{p.greeting or '…'}”", style="italic #f3ecff")
        body.append("\n\n")
        body.append(
            "Built-in preset — editable and duplicable" if p.builtin else "Custom personality",
            style="dim #8b7da8",
        )
        detail.update(body)
        self.query_one("#ps-detail", VerticalScroll).scroll_home(animate=False)

    def _update_buttons(self) -> None:
        p = self._current()
        has = p is not None
        for selector in ("#choose", "#edit", "#duplicate"):
            self.query_one(selector, Button).disabled = not has
        self.query_one("#delete", Button).disabled = not has or (p is not None and p.builtin)

    # ---------------------------------------------------------------- events
    @on(OptionList.OptionHighlighted, "#ps-list")
    def _option_highlighted(self, event: OptionList.OptionHighlighted) -> None:
        pid = event.option.id
        if pid:
            self.selected_id = pid
            self._show(pid)
            self._update_buttons()

    @on(OptionList.OptionSelected, "#ps-list")
    def _option_selected(self, event: OptionList.OptionSelected) -> None:
        if event.option.id:
            self.dismiss(event.option.id)

    @on(Button.Pressed, "#choose")
    def _choose(self) -> None:
        p = self._current()
        if p is not None:
            self.dismiss(p.id)

    @on(Button.Pressed, "#close")
    def _close(self) -> None:
        self.dismiss(None)

    @on(Button.Pressed, "#new")
    def _new(self) -> None:
        self.app.push_screen(PersonalityEditScreen(self.manager, None), self._after_edit)

    @on(Button.Pressed, "#edit")
    def _edit(self) -> None:
        p = self._current()
        if p is not None:
            self.app.push_screen(PersonalityEditScreen(self.manager, p), self._after_edit)

    @on(Button.Pressed, "#duplicate")
    def _duplicate(self) -> None:
        p = self._current()
        if p is not None:
            self.app.push_screen(
                PersonalityEditScreen(self.manager, p, duplicate=True), self._after_edit
            )

    @on(Button.Pressed, "#delete")
    def _delete(self) -> None:
        p = self._current()
        if p is None:
            return
        if p.builtin:
            self.notify(
                "Built-in presets can't be deleted — edit or duplicate her instead.",
                severity="warning",
                timeout=3,
            )
            return
        self._deleting = p
        self.app.push_screen(
            ConfirmScreen(
                "Delete personality?",
                f"Delete {p.name} ({p.archetype})? This can't be undone. "
                "Her old conversations stay in /history.",
                confirm_label="Delete",
            ),
            self._after_delete_confirm,
        )

    def _after_delete_confirm(self, confirmed: Any) -> None:
        if not confirmed or self._deleting is None:
            return
        p = self._deleting
        self._deleting = None
        try:
            self.manager.delete(p)
        except PersonalityError as exc:
            self.notify(str(exc), severity="error", timeout=3)
            return
        self.notify(f"{p.name} deleted.", timeout=2)
        refresh = getattr(self.app, "refresh_active_personality", None)
        if callable(refresh):
            refresh()
        self._reload(None)

    def _after_edit(self, saved_id: Any) -> None:
        if not saved_id:
            return
        saved_id = str(saved_id)
        self._reload(saved_id)
        p = self.manager.get(saved_id)
        if saved_id == self.active_id and p is not None:
            self.notify(f"{p.name} updated.", timeout=2)
        refresh = getattr(self.app, "refresh_active_personality", None)
        if callable(refresh):
            refresh()


# ------------------------------------------------------------------------ memory edit
class MemoryEditScreen(BaseModal):
    def __init__(self, store: MemoryStore, memory: Memory | None = None) -> None:
        super().__init__()
        self.store = store
        self.memory = memory

    def compose(self) -> ComposeResult:
        m = self.memory
        title = "Edit memory" if m is not None else "Add a memory"
        categories = [(label, key) for key, (label, _color) in CATEGORIES.items()]
        importances = [
            ("★☆☆☆☆  minor (1)", 1),
            ("★★☆☆☆  (2)", 2),
            ("★★★☆☆  normal (3)", 3),
            ("★★★★☆  important (4)", 4),
            ("★★★★★  core (5)", 5),
        ]
        with Vertical(classes="dialog dialog-medium dialog-memory-edit"):
            yield Static(title, classes="modal-title")
            yield Static(
                "Short, third-person facts work best — e.g. “The user's favorite drink is chai.”",
                classes="modal-subtitle",
            )
            with VerticalScroll(classes="form-scroll"):
                with Horizontal(classes="field-row"):
                    with Vertical(classes="field-col"):
                        yield Static("Category", classes="field-label")
                        yield Select(
                            categories,
                            value=m.category if m is not None and m.category in CATEGORIES else "fact",
                            allow_blank=False,
                            id="m-category",
                        )
                    with Vertical(classes="field-col"):
                        yield Static("Importance", classes="field-label")
                        yield Select(
                            importances,
                            value=m.importance if m is not None else 3,
                            allow_blank=False,
                            id="m-importance",
                        )
                yield Static("Memory text *", classes="field-label")
                yield Input(
                    value=m.content if m is not None else "",
                    placeholder="e.g. The user's favorite drink is chai.",
                    id="m-content",
                    max_length=500,
                )
                yield Static("Key (optional — lets updates replace the same fact)", classes="field-label")
                yield Input(
                    value=m.key if m is not None else "",
                    placeholder="favorite_drink",
                    id="m-key",
                    max_length=40,
                )
            yield Static("", id="m-error", classes="form-error")
            with Horizontal(classes="button-row"):
                yield Button("Cancel", id="cancel", compact=True)
                yield Button("Save", id="save", variant="primary", compact=True)

    def _after_mount(self) -> None:
        self.query_one("#m-content", Input).focus()

    @on(Button.Pressed, "#cancel")
    def _cancel(self) -> None:
        self.dismiss(None)

    @on(Button.Pressed, "#save")
    def _save(self) -> None:
        content = self.query_one("#m-content", Input).value.strip()
        key = self.query_one("#m-key", Input).value.strip()
        category = str(self.query_one("#m-category", Select).value or "fact")
        importance_raw = self.query_one("#m-importance", Select).value
        try:
            importance = int(importance_raw)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            importance = 3
        if not content:
            self.query_one("#m-error", Static).update("Memory text cannot be empty.")
            return
        try:
            if self.memory is not None:
                saved = self.store.update_memory(
                    self.memory.id,
                    category=category,
                    content=content,
                    key=key,
                    importance=importance,
                )
            else:
                saved, _created = self.store.add_memory(
                    category, content, key=key, importance=importance, source="manual"
                )
        except ValueError as exc:
            self.query_one("#m-error", Static).update(str(exc))
            return
        if saved is None:
            self.query_one("#m-error", Static).update("That memory no longer exists.")
            return
        self.dismiss(saved.id)


# ----------------------------------------------------------------------------- memories
class MemoryScreen(BaseModal):
    def __init__(self, store: MemoryStore) -> None:
        super().__init__()
        self.store = store
        self._rows: list[Memory] = []
        self._deleting: Memory | None = None

    def compose(self) -> ComposeResult:
        with Vertical(classes="dialog dialog-wide"):
            yield Static("Memories", classes="modal-title")
            yield Static(
                "What she remembers about you between chats. Changes apply from your next message.",
                classes="modal-subtitle",
            )
            yield DataTable(id="memory-table", cursor_type="row", zebra_stripes=True)
            yield Static("", id="memory-status", classes="status-line preview-line")
            with Horizontal(classes="button-row"):
                yield Button("Add", id="add", variant="primary", compact=True)
                yield Button("Edit", id="edit", compact=True)
                yield Button("Delete", id="delete", variant="error", compact=True)
                yield Button("Close", id="close", compact=True)

    def _after_mount(self) -> None:
        self._refresh()
        if self._rows:
            self.query_one("#memory-table", DataTable).focus()

    def _refresh(self, select_id: int | None = None) -> None:
        table = self.query_one("#memory-table", DataTable)
        cursor_row = table.cursor_row if self._rows else 0
        self._rows = self.store.list_memories()
        table.clear(columns=True)
        table.add_columns("Category", "Memory", "Imp.")
        for m in self._rows:
            label, color = CATEGORIES.get(m.category, (m.category.title(), "#a6b8ff"))
            table.add_row(Text(label, style=f"bold {color}"), m.content, f"{m.importance}/5", key=str(m.id))

        has = bool(self._rows)
        self.query_one("#edit", Button).disabled = not has
        self.query_one("#delete", Button).disabled = not has
        if not has:
            self.query_one("#memory-status", Static).update(
                Text(
                    "No memories yet — she'll pick things up as you chat, or add one with “Add”.",
                    style="italic #9a8db5",
                )
            )
            return

        target_idx = min(cursor_row, len(self._rows) - 1)
        if select_id is not None:
            for i, m in enumerate(self._rows):
                if m.id == select_id:
                    target_idx = i
                    break
        table.move_cursor(row=target_idx, column=0, animate=False)
        self._show_preview(target_idx)

    def _show_preview(self, index: int) -> None:
        status = self.query_one("#memory-status", Static)
        if not (0 <= index < len(self._rows)):
            return
        m = self._rows[index]
        label, color = CATEGORIES.get(m.category, (m.category.title(), "#a6b8ff"))
        body = Text()
        body.append(f"{len(self._rows)} saved  ·  ", style="dim #8b7da8")
        body.append(f"{label}  ·  importance {m.importance}/5\n", style=f"bold {color}")
        body.append(m.content, style="#e9e2f7")
        status.update(body)

    def _selected(self) -> Memory | None:
        table = self.query_one("#memory-table", DataTable)
        row = table.cursor_row
        if 0 <= row < len(self._rows):
            return self._rows[row]
        return None

    def refresh_memories(self) -> None:
        """Called when background memory extraction adds entries while this screen is open."""
        selected = self._selected()
        self._refresh(select_id=selected.id if selected else None)

    @on(DataTable.RowHighlighted, "#memory-table")
    def _row_highlighted(self, event: DataTable.RowHighlighted) -> None:
        self._show_preview(event.cursor_row)

    @on(DataTable.RowSelected, "#memory-table")
    def _row_selected(self, event: DataTable.RowSelected) -> None:
        if 0 <= event.cursor_row < len(self._rows):
            self._open_edit(self._rows[event.cursor_row])

    @on(Button.Pressed, "#add")
    def _add(self) -> None:
        self.app.push_screen(MemoryEditScreen(self.store, None), self._after_edit)

    @on(Button.Pressed, "#edit")
    def _edit(self) -> None:
        m = self._selected()
        if m is not None:
            self._open_edit(m)

    def _open_edit(self, memory: Memory) -> None:
        self.app.push_screen(MemoryEditScreen(self.store, memory), self._after_edit)

    def _after_edit(self, memory_id: Any) -> None:
        if memory_id is None:
            return
        try:
            mid = int(memory_id)
        except (TypeError, ValueError):
            mid = None
        self._refresh(select_id=mid)
        self.notify("Memory saved.", timeout=2)

    @on(Button.Pressed, "#delete")
    def _delete(self) -> None:
        m = self._selected()
        if m is None:
            return
        self._deleting = m
        preview = m.content if len(m.content) <= 90 else m.content[:87] + "…"
        self.app.push_screen(
            ConfirmScreen(
                "Delete memory?",
                f"Delete “{preview}”? This can't be undone.",
                confirm_label="Delete",
            ),
            self._after_delete_confirm,
        )

    def _after_delete_confirm(self, confirmed: Any) -> None:
        if not confirmed or self._deleting is None:
            return
        m = self._deleting
        self._deleting = None
        if self.store.delete_memory(m.id):
            self.notify("Memory deleted.", timeout=2)
        self._refresh()

    @on(Button.Pressed, "#close")
    def _close(self) -> None:
        self.dismiss(None)


# ------------------------------------------------------------------------------- models
class ModelsScreen(BaseModal):
    def __init__(self, client: OllamaClient, settings: Settings) -> None:
        super().__init__()
        self.client = client
        self.settings = settings
        self.models: list[Any] = []
        self.pulling = False
        self._last_pull_text = ""
        self._pull_name = ""

    def compose(self) -> ComposeResult:
        with Vertical(classes="dialog dialog-wide"):
            yield Static("Models", classes="modal-title")
            yield Static(
                "Installed Ollama models. Under 2B parameters is recommended for smooth CPU chat.",
                classes="modal-subtitle",
            )
            yield DataTable(id="models-table", cursor_type="row", zebra_stripes=True)
            yield Static("", id="models-status", classes="status-line preview-line")
            with Horizontal(classes="pull-row"):
                yield Input(
                    placeholder="Pull a model, e.g. qwen3:1.7b  (about 1.4 GB)",
                    id="pull-input",
                )
                yield Button("Pull", id="pull-btn", variant="primary")
            with Horizontal(classes="button-row"):
                yield Button("Use selected", id="use-btn", variant="primary", compact=True)
                yield Button("Refresh", id="refresh-btn", compact=True)
                yield Button("Close", id="close-btn", compact=True)

    def _after_mount(self) -> None:
        self._set_status("Looking for local models…")
        table = self.query_one("#models-table", DataTable)
        table.clear(columns=True)
        table.add_columns("Model", "Params", "Size", "Fit", "Status")
        self.query_one("#use-btn", Button).disabled = True
        self._load_models_worker()

    def _set_status(self, text: str, style: str = "#b8abcf") -> None:
        self.query_one("#models-status", Static).update(Text(text, style=style))

    # ------------------------------------------------------------- loading models
    @work(thread=True, exclusive=True, group="models-load")
    def _load_models_worker(self) -> None:
        try:
            models = self.client.list_models()
            error = None
        except OllamaError as exc:
            models, error = [], str(exc)
        except Exception as exc:  # keep the UI alive even on weird failures
            models, error = [], f"Unexpected error while listing models: {exc}"
        try:
            self.app.call_from_thread(self._apply_models, models, error)
        except RuntimeError:
            pass

    def _apply_models(self, models: list[Any], error: str | None) -> None:
        if self.pulling:
            return
        table = self.query_one("#models-table", DataTable)
        table.clear(columns=True)
        table.add_columns("Model", "Params", "Size", "Fit", "Status")
        if error:
            self.models = []
            self._set_status(error, "#ff9f80")
            self.query_one("#use-btn", Button).disabled = True
            return
        self.models = list(models)
        active_index = None
        for i, m in enumerate(self.models):
            params = m.parameter_size or (
                f"{m.params_billions:g}B" if m.params_billions else "?"
            )
            fit = "small ✓" if m.is_small else "large"
            status = "● active" if model_matches(m.name, self.settings.model) else ""
            if status:
                active_index = i
            table.add_row(m.name, params, m.size_label, fit, status, key=m.name)
        has = bool(self.models)
        self.query_one("#use-btn", Button).disabled = not has
        if not has:
            self._set_status(
                "No models installed yet. Pull one below — qwen3:1.7b is a great place to start (~1.4 GB).",
                "#ffd28a",
            )
            return
        self._set_status(
            f"{len(self.models)} installed  ·  recommended: ≤2B parameters  ·  active: {self.settings.model}"
        )
        if active_index is not None:
            table.move_cursor(row=active_index, column=0, animate=False)

    # ------------------------------------------------------------- selecting models
    def _choose_index(self, index: int) -> None:
        if self.pulling:
            self.notify("Still pulling a model — hang on a moment.", severity="warning", timeout=2)
            return
        if 0 <= index < len(self.models):
            self.dismiss(self.models[index].name)

    @on(DataTable.RowSelected, "#models-table")
    def _row_selected(self, event: DataTable.RowSelected) -> None:
        self._choose_index(event.cursor_row)

    @on(Button.Pressed, "#use-btn")
    def _use_selected(self) -> None:
        if not self.models:
            self.notify("No models to choose yet — pull one first.", severity="warning", timeout=2)
            return
        self._choose_index(self.query_one("#models-table", DataTable).cursor_row)

    @on(Button.Pressed, "#refresh-btn")
    def _refresh(self) -> None:
        if self.pulling:
            return
        self._set_status("Refreshing model list…")
        self._load_models_worker()

    # -------------------------------------------------------------------- pulling
    @on(Input.Submitted, "#pull-input")
    def _pull_submitted(self, event: Input.Submitted) -> None:
        self._start_pull()

    @on(Button.Pressed, "#pull-btn")
    def _pull_pressed(self) -> None:
        self._start_pull()

    def _set_pull_controls(self, enabled: bool) -> None:
        self.query_one("#pull-input", Input).disabled = not enabled
        self.query_one("#pull-btn", Button).disabled = not enabled
        self.query_one("#refresh-btn", Button).disabled = not enabled
        self.query_one("#use-btn", Button).disabled = (not enabled) or (not self.models)
        self.query_one("#models-table", DataTable).disabled = not enabled

    def _start_pull(self) -> None:
        if self.pulling:
            return
        name = self.query_one("#pull-input", Input).value.strip()
        if not name:
            self._set_status("Type a model name first, e.g. qwen3:1.7b", "#ffd28a")
            return
        if re.search(r"\s", name) or name.startswith("-"):
            self._set_status("Model names can't contain spaces. Example: qwen3:1.7b", "#ff9f80")
            return
        self.pulling = True
        self._pull_name = name
        self._last_pull_text = ""
        self._set_pull_controls(False)
        self.query_one("#close-btn", Button).disabled = True
        self._set_status(f"Starting pull of {name}…", "bold #d7b8ff")
        self._pull_worker(name)

    @staticmethod
    def _format_pull(obj: dict[str, Any], model: str) -> str:
        status = str(obj.get("status") or "working")
        total = obj.get("total")
        completed = obj.get("completed")
        if isinstance(total, (int, float)) and total > 0 and isinstance(completed, (int, float)):
            pct = max(0, min(100, int(completed * 100 / total)))
            return f"{status} — {pct}%  ({format_bytes(completed)} / {format_bytes(total)})"
        if status.lower() == "success":
            return f"{model} is ready ✓"
        return f"{status}…"

    @work(thread=True, exclusive=True, group="models-pull")
    def _pull_worker(self, model: str) -> None:
        error: str | None = None
        try:
            for obj in self.client.pull_stream(model):
                text = self._format_pull(obj, model)
                try:
                    self.app.call_from_thread(self._update_pull_status, text)
                except RuntimeError:
                    return
        except OllamaError as exc:
            error = str(exc)
        except Exception as exc:
            error = f"Unexpected error: {exc}"
        try:
            self.app.call_from_thread(self._pull_finished, model, error)
        except RuntimeError:
            pass

    def _update_pull_status(self, text: str) -> None:
        if not self.pulling:
            return
        if text != self._last_pull_text:
            self._last_pull_text = text
            self._set_status(text, "bold #d7b8ff")

    def _pull_finished(self, model: str, error: str | None) -> None:
        self.pulling = False
        self._set_pull_controls(True)
        self.query_one("#close-btn", Button).disabled = False
        if error:
            self._set_status(f"Pull failed: {error}", "#ff9f80")
            self.notify("Couldn't pull that model — see the message above.", severity="error", timeout=4)
            return
        self.dismiss(model)

    def action_close_modal(self) -> None:
        if self.pulling:
            self.notify(f"Still pulling {self._pull_name} — hang on a moment.", severity="warning", timeout=2)
            return
        self.dismiss(None)

    @on(Button.Pressed, "#close-btn")
    def _close(self) -> None:
        self.action_close_modal()


# ------------------------------------------------------------------------------ history
class HistoryScreen(BaseModal):
    def __init__(
        self,
        store: MemoryStore,
        manager: PersonalityManager,
        active_conversation_id: int | None,
    ) -> None:
        super().__init__()
        self.store = store
        self.manager = manager
        self.active_conversation_id = active_conversation_id
        self.conversations: list[Any] = []
        self._deleting_id: int | None = None

    def compose(self) -> ComposeResult:
        with Vertical(classes="dialog dialog-wide"):
            yield Static("Conversation history", classes="modal-title")
            yield Static(
                "Reopen a past chat or delete ones you don't need. Memories are kept separately.",
                classes="modal-subtitle",
            )
            yield DataTable(id="history-table", cursor_type="row", zebra_stripes=True)
            yield Static("", id="history-status", classes="status-line preview-line")
            with Horizontal(classes="button-row"):
                yield Button("Open", id="open", variant="primary", compact=True)
                yield Button("Delete", id="delete", variant="error", compact=True)
                yield Button("Close", id="close", compact=True)

    def _after_mount(self) -> None:
        self._refresh(select_id=self.active_conversation_id)
        self.query_one("#history-table", DataTable).focus()

    @staticmethod
    def _when(stamp: str) -> str:
        parsed = parse_time(stamp)
        if parsed is not None:
            return parsed.strftime("%b %d, %H:%M")
        return (stamp or "")[:16]

    def _refresh(self, select_id: int | None = None) -> None:
        table = self.query_one("#history-table", DataTable)
        previous_row = table.cursor_row if self.conversations else 0
        self.conversations = self.store.list_conversations()
        table.clear(columns=True)
        table.add_columns("Personality", "Title", "Last message", "Msgs")
        for c in self.conversations:
            p = self.manager.get(c.personality_id)
            who = p.name if p is not None else f"{c.personality_id} (missing)"
            table.add_row(who, c.title, self._when(c.updated_at), str(c.message_count), key=str(c.id))

        has = bool(self.conversations)
        self.query_one("#open", Button).disabled = not has
        self.query_one("#delete", Button).disabled = not has
        if not has:
            self.query_one("#history-status", Static).update(
                Text(
                    "No conversations yet — start chatting and they'll show up here.",
                    style="italic #9a8db5",
                )
            )
            return
        target = min(previous_row, len(self.conversations) - 1)
        if select_id is not None:
            for i, c in enumerate(self.conversations):
                if c.id == select_id:
                    target = i
                    break
        table.move_cursor(row=target, column=0, animate=False)
        self._show_preview(target)

    def _show_preview(self, index: int) -> None:
        status = self.query_one("#history-status", Static)
        if not (0 <= index < len(self.conversations)):
            return
        c = self.conversations[index]
        p = self.manager.get(c.personality_id)
        body = Text()
        if c.id == self.active_conversation_id:
            body.append("● current  ", style="bold #ff9ecb")
        else:
            body.append("○  ", style="dim #8b7da8")
        body.append(f"{p.name if p else c.personality_id}  ·  ", style=f"bold {p.color if p else '#cbbfe6'}")
        body.append(f"“{c.preview or '(no messages yet)'}”", style="#e4dcf4")
        status.update(body)

    def _selected_index(self) -> int | None:
        table = self.query_one("#history-table", DataTable)
        row = table.cursor_row
        if 0 <= row < len(self.conversations):
            return row
        return None

    @on(DataTable.RowHighlighted, "#history-table")
    def _row_highlighted(self, event: DataTable.RowHighlighted) -> None:
        self._show_preview(event.cursor_row)

    @on(DataTable.RowSelected, "#history-table")
    def _row_selected(self, event: DataTable.RowSelected) -> None:
        if 0 <= event.cursor_row < len(self.conversations):
            self.dismiss(self.conversations[event.cursor_row].id)

    @on(Button.Pressed, "#open")
    def _open(self) -> None:
        index = self._selected_index()
        if index is not None:
            self.dismiss(self.conversations[index].id)

    @on(Button.Pressed, "#delete")
    def _delete(self) -> None:
        index = self._selected_index()
        if index is None:
            return
        c = self.conversations[index]
        self._deleting_id = c.id
        title = c.title if len(c.title) <= 60 else c.title[:57] + "…"
        self.app.push_screen(
            ConfirmScreen(
                "Delete conversation?",
                f"Delete “{title}” and its {c.message_count} messages? This can't be undone. "
                "Memories are kept separately.",
                confirm_label="Delete",
            ),
            self._after_delete_confirm,
        )

    def _after_delete_confirm(self, confirmed: Any) -> None:
        if not confirmed or self._deleting_id is None:
            return
        cid = self._deleting_id
        self._deleting_id = None
        self.store.delete_conversation(cid)
        self.notify("Conversation deleted.", timeout=2)
        self._refresh()

    @on(Button.Pressed, "#close")
    def _close(self) -> None:
        self.dismiss(None)


# ----------------------------------------------------------------------------- settings
class SettingsScreen(BaseModal):
    def __init__(self, settings: Settings) -> None:
        super().__init__()
        self.original = settings
        self.settings = Settings.from_dict(settings.to_dict())

    def compose(self) -> ComposeResult:
        s = self.settings
        max_token_options = select_with_current(
            [
                ("Short — about two sentences (160)", 160),
                ("Balanced (220)", 220),
                ("Longer (320)", 320),
                ("Detailed (480)", 480),
            ],
            s.max_tokens,
        )
        ctx_options = select_with_current(
            [
                ("2048 — lightest on CPU", 2048),
                ("4096 — recommended on CPU", 4096),
                ("8192 — longer chats, more RAM", 8192),
            ],
            s.num_ctx,
        )
        history_options = select_with_current(
            [("8 messages", 8), ("12 messages", 12), ("16 messages", 16), ("24 messages", 24), ("32 messages", 32)],
            s.history_messages,
        )
        memory_options = select_with_current(
            [("0 — don't inject memories", 0), ("4 memories", 4), ("6 memories", 6), ("8 memories", 8), ("10 memories", 10)],
            s.memory_limit,
        )
        with Vertical(classes="dialog dialog-medium dialog-settings"):
            yield Static("Settings", classes="modal-title")
            yield Static(
                f"Active model: {s.model}  ·  change it with /model. Other changes apply from your next reply.",
                classes="modal-subtitle",
            )
            with VerticalScroll(classes="form-scroll"):
                yield Static("Temperature (0.0–1.5) — lower is steadier, higher is wilder", classes="field-label")
                yield Input(value=f"{s.temperature:g}", id="s-temp", placeholder="0.75")
                with Horizontal(classes="field-row"):
                    with Vertical(classes="field-col"):
                        yield Static("Reply length", classes="field-label")
                        yield Select(max_token_options, value=s.max_tokens, allow_blank=False, id="s-max-tokens")
                    with Vertical(classes="field-col"):
                        yield Static("Context window", classes="field-label")
                        yield Select(ctx_options, value=s.num_ctx, allow_blank=False, id="s-num-ctx")
                with Horizontal(classes="field-row"):
                    with Vertical(classes="field-col"):
                        yield Static("Recent history sent", classes="field-label")
                        yield Select(history_options, value=s.history_messages, allow_blank=False, id="s-history")
                    with Vertical(classes="field-col"):
                        yield Static("Memories retrieved per reply", classes="field-label")
                        yield Select(memory_options, value=s.memory_limit, allow_blank=False, id="s-memory-limit")
                with Horizontal(classes="switch-row"):
                    yield Static("Auto memory — catch facts with offline patterns", classes="switch-label")
                    yield Switch(value=s.auto_memory, animate=False, id="s-auto-memory")
                with Horizontal(classes="switch-row"):
                    yield Static("Smart memory — ask the model to extract facts the patterns miss (slower)", classes="switch-label")
                    yield Switch(value=s.smart_memory, animate=False, id="s-smart-memory")
                with Horizontal(classes="switch-row"):
                    yield Static("Typing indicator while she replies", classes="switch-label")
                    yield Switch(value=s.typing_indicator, animate=False, id="s-typing")
                with Horizontal(classes="switch-row"):
                    yield Static("Stream replies as they are written", classes="switch-label")
                    yield Switch(value=s.stream, animate=False, id="s-stream")
                yield Static("Ollama host", classes="field-label")
                yield Input(value=s.host, id="s-host", placeholder="http://127.0.0.1:11434")
            yield Static("", id="s-error", classes="form-error")
            with Horizontal(classes="button-row"):
                yield Button("Cancel", id="cancel", compact=True)
                yield Button("Save", id="save", variant="primary", compact=True)

    def _after_mount(self) -> None:
        self.query_one("#s-temp", Input).focus()

    def _fail(self, message: str) -> None:
        self.query_one("#s-error", Static).update(message)

    @on(Button.Pressed, "#cancel")
    def _cancel(self) -> None:
        self.dismiss(None)

    @on(Button.Pressed, "#save")
    def _save(self) -> None:
        raw_temp = self.query_one("#s-temp", Input).value.strip()
        try:
            temperature = float(raw_temp)
        except ValueError:
            self._fail("Temperature must be a number between 0.0 and 1.5.")
            return
        if not (0.0 <= temperature <= 1.5):
            self._fail("Temperature must be between 0.0 and 1.5.")
            return

        host_raw = self.query_one("#s-host", Input).value.strip()
        host = normalize_host(host_raw or self.original.host)
        if not re.match(r"^https?://[^\s/]+", host):
            self._fail("Ollama host must look like http://127.0.0.1:11434.")
            return

        def select_int(selector: str, fallback: int) -> int:
            value = self.query_one(selector, Select).value
            try:
                return int(value)  # type: ignore[arg-type]
            except (TypeError, ValueError):
                return fallback

        data = self.settings.to_dict()
        data.update(
            {
                "temperature": temperature,
                "max_tokens": select_int("#s-max-tokens", self.original.max_tokens),
                "num_ctx": select_int("#s-num-ctx", self.original.num_ctx),
                "history_messages": select_int("#s-history", self.original.history_messages),
                "memory_limit": select_int("#s-memory-limit", self.original.memory_limit),
                "auto_memory": bool(self.query_one("#s-auto-memory", Switch).value),
                "smart_memory": bool(self.query_one("#s-smart-memory", Switch).value),
                "typing_indicator": bool(self.query_one("#s-typing", Switch).value),
                "stream": bool(self.query_one("#s-stream", Switch).value),
                "host": host,
            }
        )
        new_settings = Settings.from_dict(data)
        self.dismiss(new_settings)


__all__ = [
    "ConfirmScreen",
    "HelpScreen",
    "HistoryScreen",
    "MemoryEditScreen",
    "MemoryScreen",
    "ModelsScreen",
    "PersonalityEditScreen",
    "PersonalityScreen",
    "SettingsScreen",
]
