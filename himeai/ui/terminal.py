"""Main Textual application for HimeAI."""

from __future__ import annotations

from typing import Any

from rich.text import Text
from textual import on, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.widgets import Button, Input, Static

from ..config import Settings
from ..core.conversation import ConversationEngine, clean_reply
from ..core.extractor import extract_heuristics
from ..core.memory import Conversation, MemoryStore
from ..core.ollama_client import (
    ModelMissing,
    OllamaClient,
    OllamaError,
    OllamaUnavailable,
    model_matches,
)
from ..core.personality import Personality, PersonalityManager
from .screens import (
    HelpScreen,
    HistoryScreen,
    MemoryScreen,
    ModelsScreen,
    PersonalityScreen,
    SettingsScreen,
)
from .widgets import ChatView, MessageCard, TypingCard


class HimeApp(App):
    TITLE = "HimeAI"
    SUB_TITLE = "your local AI girlfriend"
    ENABLE_COMMAND_PALETTE = False
    BINDINGS = [Binding("ctrl+q", "quit", "Quit", show=False)]

    CSS = """
    Screen {
        background: #0a0812;
        color: #ece7f7;
    }
    #shell {
        height: 100%;
        width: 100%;
        background: #0a0812;
    }
    #topbar {
        height: 3;
        padding: 0 2;
        background: #120e1d;
        border-bottom: solid #2a2140;
        layout: horizontal;
        align-vertical: middle;
    }
    #brand {
        width: auto;
        height: 1fr;
        padding-right: 2;
        content-align: left middle;
    }
    #identity {
        width: 1fr;
        height: 1fr;
        content-align: left middle;
    }
    #status {
        width: auto;
        height: 1fr;
        padding-left: 1;
        content-align: right middle;
    }
    #chat {
        height: 1fr;
        padding: 1 2 0 2;
        background: #0a0812;
        scrollbar-size-vertical: 1;
    }
    #hints {
        height: 1;
        padding: 0 2;
        background: #0a0812;
    }
    #composer {
        height: auto;
        padding: 0 2 1 2;
        background: #0a0812;
        layout: horizontal;
        align-vertical: middle;
    }
    #input {
        width: 1fr;
        background: #161122;
        border: tall #352b52;
        color: #f2edff;
    }
    #input:focus {
        border: tall #c47bff;
        background: #1a1429;
    }
    #input:disabled {
        background: #100d1a;
        color: #6f6585;
        border: tall #241d35;
    }
    #send {
        width: 10;
        height: 3;
        margin-left: 1;
        background: #7c3aed;
        color: #ffffff;
        border: none;
        text-style: bold;
    }
    #send:hover {
        background: #9358f5;
    }
    #send:disabled {
        background: #2a223a;
        color: #6d6385;
    }
    .msg-card {
        height: auto;
        width: 100%;
        margin: 0 0 1 0;
    }
    .notice {
        height: auto;
        width: 100%;
        margin: 0 0 1 0;
        padding: 0 1;
    }
    .notice-error {
        height: auto;
        width: 100%;
        margin: 0 0 1 0;
    }

    /* ---------------------------------------------------------------- modals */
    ModalScreen {
        align: center middle;
        background: #05040a 75%;
    }
    .dialog {
        background: #130f20;
        border: round #3a2f57;
        padding: 1 2;
        width: 92%;
        height: 90%;
        max-width: 110;
        max-height: 42;
    }
    .dialog-wide {
        width: 94%;
        height: 92%;
        max-width: 112;
        max-height: 44;
    }
    .dialog-tall {
        width: 94%;
        height: 94%;
        max-width: 106;
        max-height: 46;
    }
    .dialog-medium {
        width: 90%;
        height: 92%;
        max-width: 88;
        max-height: 38;
    }
    .dialog-narrow {
        width: 90%;
        height: 84%;
        max-width: 80;
        max-height: 34;
    }
    .dialog-help {
        height: 88%;
        max-height: 36;
    }
    .dialog-confirm {
        width: 64;
        max-width: 94%;
        height: auto;
        max-height: 70%;
        padding: 1 2;
    }
    .modal-title {
        height: 1;
        color: #f3d9ff;
        text-style: bold;
    }
    .modal-subtitle {
        height: auto;
        color: #9a8db5;
        margin-bottom: 1;
    }
    .help-body {
        height: auto;
    }
    .confirm-body {
        height: auto;
        color: #e3dcf2;
        margin: 1 0;
    }
    .button-row {
        height: 1;
        layout: horizontal;
        align-horizontal: right;
        margin-top: 1;
    }
    .button-row Button {
        width: auto;
        min-width: 8;
        height: 1;
        margin-left: 1;
    }
    .form-scroll {
        height: 1fr;
        padding-right: 1;
        scrollbar-size-vertical: 1;
    }
    .field-row {
        height: auto;
        layout: horizontal;
    }
    .field-col {
        width: 1fr;
        height: auto;
        margin-right: 1;
    }
    .field-col-small {
        width: 14;
    }
    .field-label {
        height: 1;
        margin-top: 1;
        color: #b9a9da;
    }
    .field-input {
        margin-bottom: 0;
    }
    .form-error {
        height: auto;
        min-height: 1;
        color: #ff8f7a;
    }
    .status-line {
        height: 1;
        margin-top: 1;
        color: #a99cc4;
    }
    .preview-line {
        height: auto;
        min-height: 1;
    }
    .dim-line {
        height: auto;
        color: #8d80aa;
    }
    .pull-row {
        height: 3;
        layout: horizontal;
        margin-top: 1;
    }
    .pull-row Input {
        width: 1fr;
    }
    .pull-row Button {
        width: 9;
        height: 3;
        margin-left: 1;
    }
    .switch-row {
        height: 3;
        layout: horizontal;
        align-vertical: middle;
    }
    .switch-label {
        width: 1fr;
        height: 3;
        content-align: left middle;
        color: #d9cfee;
    }
    .switch-row Switch {
        margin-left: 1;
    }
    DataTable {
        height: 1fr;
        background: #0f0c18;
        border: round #2f2745;
    }
    OptionList {
        height: 1fr;
        background: #0f0c18;
        border: round #2f2745;
    }
    #ps-content {
        height: 1fr;
        layout: horizontal;
    }
    #ps-list {
        width: 40%;
        height: 1fr;
    }
    #ps-detail {
        width: 1fr;
        height: 1fr;
        padding: 0 0 0 2;
    }
    #ps-detail-text {
        width: 100%;
        height: auto;
    }
    #memory-table, #history-table, #models-table {
        height: 1fr;
    }
    #p-description {
        height: 3;
    }
    #p-prompt {
        height: 8;
    }
    """

    def __init__(self) -> None:
        super().__init__()
        self.settings = Settings.load()
        self.store = MemoryStore()
        self.manager = PersonalityManager()
        self.client = OllamaClient(self.settings.host)
        self.engine = ConversationEngine(self.client, self.store, self.settings)
        self.personality: Personality = self.manager.get(self.settings.personality_id) or self.manager.default()
        self.conversation: Conversation | None = None
        self.generating = False
        self.server_ready: bool | None = None
        self.model_installed: bool | None = None
        self._reply_card: MessageCard | None = None
        self._typing_card: TypingCard | None = None
        self._missing_notice_shown = False
        self._startup_failure_shown = False

    # ------------------------------------------------------------------- layout
    def compose(self) -> ComposeResult:
        with Vertical(id="shell"):
            with Horizontal(id="topbar"):
                yield Static("", id="brand")
                yield Static("", id="identity")
                yield Static("", id="status")
            yield ChatView(id="chat")
            yield Static("", id="hints")
            with Horizontal(id="composer"):
                yield Input(id="input", placeholder="Type a message…")
                yield Button("Send", id="send", variant="primary")

    @property
    def chat(self) -> ChatView:
        return self.query_one("#chat", ChatView)

    def on_mount(self) -> None:
        if self.manager.get(self.settings.personality_id) is None:
            self.personality = self.manager.default()
            self.settings.personality_id = self.personality.id
            self.settings.save()
        else:
            self.personality = self.manager.get(self.settings.personality_id) or self.manager.default()

        self.query_one("#hints", Static).update(
            Text(
                "/help  ·  /personality  ·  /models  ·  /memory  ·  /history  ·  /settings  ·  /clear  ·  /exit",
                style="#7f739a",
            )
        )
        self._update_topbar()
        self._set_input_placeholder()
        self.run_worker(self._load_initial_conversation(), group="ui")
        self._startup_worker()
        self.call_after_refresh(self._focus_input)
        if self.settings.first_run:
            self.call_after_refresh(self._open_personality_first_run)

    def _focus_input(self) -> None:
        """Put the cursor back in the message box when the main screen is active."""
        if len(self.screen_stack) != 1 or self.generating:
            return
        try:
            self.query_one("#input", Input).focus()
        except Exception:
            pass

    def on_unmount(self) -> None:
        self.store.close()

    # -------------------------------------------------------------------- header
    def _update_topbar(self) -> None:
        try:
            self.query_one("#brand", Static).update(Text("✦ HimeAI", style="bold #f0a6ff"))
        except Exception:
            return
        p = self.personality
        identity = Text()
        identity.append(f"{p.emoji}  ")
        identity.append(p.name, style=f"bold {p.color}")
        identity.append(f"  ·  {p.archetype}", style="#cfc4e8")
        self.query_one("#identity", Static).update(identity)
        self._update_status()

    def _update_status(self) -> None:
        try:
            status = self.query_one("#status", Static)
        except Exception:
            return
        if self.generating:
            status.update(Text("● typing…", style="bold #ffcf7a"))
        elif self.server_ready is None:
            status.update(Text("○ connecting…", style="dim #9a8db5"))
        elif self.server_ready is False:
            status.update(Text("○ Ollama offline", style="#ff9f80"))
        elif self.model_installed is False:
            status.update(Text(f"● {self.settings.model} missing", style="#ffb86b"))
        else:
            status.update(Text(f"● {self.settings.model}", style="#8de6a8"))

    def _set_input_placeholder(self) -> None:
        try:
            self.query_one("#input", Input).placeholder = (
                f"Message {self.personality.name}…  (type /help for commands)"
            )
        except Exception:
            pass

    def _set_busy(self, busy: bool) -> None:
        self.query_one("#input", Input).disabled = busy
        self.query_one("#send", Button).disabled = busy
        if not busy:
            self.query_one("#input", Input).focus()

    # ----------------------------------------------------------------- startup
    @work(thread=True, exclusive=True, group="startup")
    def _startup_worker(self) -> None:
        ok, note = self.client.ensure_server(30)
        model_names: list[str] = []
        error: str | None = None
        if ok:
            try:
                model_names = [m.name for m in self.client.list_models()]
            except OllamaError as exc:
                error = str(exc)
        else:
            error = note
        self._post_to_ui(self._apply_startup_result, ok, note, model_names, error)

    def _post_to_ui(self, callback: Any, *args: Any) -> None:
        try:
            self.call_from_thread(callback, *args)
        except RuntimeError:
            pass

    @work(thread=True, exclusive=True, group="warmup")
    def _warmup_worker(self, model: str) -> None:
        """Load the active model in the background so the first reply isn't slow."""
        try:
            self.client.preload_model(model)
        except Exception:
            pass

    def _apply_startup_result(
        self, ok: bool, note: str, model_names: list[str], error: str | None
    ) -> None:
        self.server_ready = bool(ok)
        if ok:
            installed = any(model_matches(name, self.settings.model) for name in model_names)
            self.model_installed = installed
            if not installed and not self._missing_notice_shown:
                self._missing_notice_shown = True
                self.call_later(self._show_model_missing_notice, self.settings.model)
            if installed:
                self._warmup_worker(self.settings.model)
        elif not self._startup_failure_shown:
            self._startup_failure_shown = True
            self.call_later(self._show_startup_error, error or note or "Ollama isn't reachable.")
        self._update_status()

    async def _show_model_missing_notice(self, model: str) -> None:
        await self.chat.add_error(
            f"Model '{model}' isn't installed yet.\n"
            f"Pull it with:  ollama pull {model}\n"
            "Or type /model to pick or download a model."
        )

    async def _show_startup_error(self, message: str) -> None:
        await self.chat.add_error(message)

    def _open_personality_first_run(self) -> None:
        self.push_screen(
            PersonalityScreen(self.manager, self.personality.id),
            self._on_personality_screen_closed,
        )

    # --------------------------------------------------------------- conversations
    async def _load_initial_conversation(self) -> None:
        conv = self.store.get_latest_conversation(self.personality.id)
        if conv is not None:
            notice = None
            if conv.message_count > 0:
                notice = "Resumed your last chat — /clear starts fresh, /history shows older chats."
            await self._load_conversation(conv.id, notice=notice)
        else:
            await self._new_conversation()

    def _discard_if_untouched(self) -> None:
        """Drop the current chat if the user never said anything in it."""
        if self.conversation is None:
            return
        msgs = self.store.get_messages(self.conversation.id)
        if not any(m.role == "user" for m in msgs):
            self.store.delete_conversation(self.conversation.id)
            self.conversation = None

    async def _new_conversation(self, notice: str | None = None, toast: str | None = None) -> None:
        self.conversation = self.store.create_conversation(self.personality.id)
        await self.chat.clear_cards()
        if notice:
            await self.chat.add_notice(notice)
        if self.personality.greeting:
            msg = self.store.add_message(self.conversation.id, "assistant", self.personality.greeting)
            await self.chat.add_assistant(self.personality.greeting, self.personality, timestamp=msg.created_at)
        if toast:
            self.notify(toast, timeout=2)

    async def _load_conversation(self, conversation_id: int, notice: str | None = None) -> bool:
        conv = self.store.get_conversation(conversation_id)
        if conv is None:
            return False
        p = self.manager.get(conv.personality_id) or self.manager.default()
        personality_changed = p.id != self.settings.personality_id
        self.personality = p
        self.settings.personality_id = p.id
        if personality_changed:
            self.settings.save()
        self._update_topbar()
        self._set_input_placeholder()

        self.conversation = conv
        await self.chat.clear_cards()
        messages = self.store.get_messages(conv.id)
        if notice:
            await self.chat.add_notice(notice)
        if not messages:
            if p.greeting:
                greeting = self.store.add_message(conv.id, "assistant", p.greeting)
                await self.chat.add_assistant(p.greeting, p, timestamp=greeting.created_at)
            return True

        limit = 200
        if len(messages) > limit:
            await self.chat.add_notice(f"Showing the last {limit} of {len(messages)} messages.")
            messages = messages[-limit:]
        for m in messages:
            if m.role == "user":
                await self.chat.add_user(m.content, m.created_at)
            elif m.role == "assistant":
                await self.chat.add_assistant(m.content, p, m.created_at)
        return True

    async def _on_history_screen_closed(self, conversation_id: Any) -> None:
        self.call_after_refresh(self._focus_input)
        if conversation_id is not None:
            try:
                cid = int(conversation_id)
            except (TypeError, ValueError):
                return
            await self._load_conversation(cid)
            return
        # Closed without opening anything: if the active chat was deleted, start fresh.
        if self.conversation is None or self.store.get_conversation(self.conversation.id) is None:
            if self.manager.get(self.settings.personality_id) is None:
                self.personality = self.manager.default()
                self.settings.personality_id = self.personality.id
                self.settings.save()
                self._update_topbar()
                self._set_input_placeholder()
            await self._new_conversation()

    # --------------------------------------------------------------- personalities
    async def _on_personality_screen_closed(self, pid: Any) -> None:
        self.call_after_refresh(self._focus_input)
        was_first = self.settings.first_run
        active_exists = self.manager.get(self.settings.personality_id) is not None
        if pid is None:
            if was_first or not active_exists:
                candidate = self.personality.id
                pid = candidate if self.manager.get(candidate) is not None else self.manager.default().id
            else:
                self.refresh_active_personality()
                return
        pid = str(pid)
        if was_first:
            self.settings.first_run = False
            self.settings.save()
        if pid == self.settings.personality_id and self.manager.get(pid) is not None:
            self.refresh_active_personality()
            return
        await self._activate_personality(pid, start_new=True)

    async def _activate_personality(self, pid: str, start_new: bool = True) -> None:
        p = self.manager.get(pid)
        if p is None:
            p = self.manager.default()
        self.personality = p
        self.settings.personality_id = p.id
        self.settings.first_run = False
        self.settings.save()
        self._update_topbar()
        self._set_input_placeholder()
        if start_new or self.conversation is None or self.store.get_conversation(self.conversation.id) is None:
            self._discard_if_untouched()
            await self._new_conversation()
            self.notify(f"{p.emoji} You're chatting with {p.name} now.", timeout=2)
        else:
            self.notify(f"{p.emoji} {p.name} is here.", timeout=2)

    def refresh_active_personality(self) -> None:
        """Refresh the header/chat after an edit or delete in the personality screen."""
        p = self.manager.get(self.settings.personality_id)
        if p is None:
            return
        self.personality = p
        try:
            self._update_topbar()
            self._set_input_placeholder()
        except Exception:
            return
        if not self.generating and self.conversation is not None:
            self.call_later(self._rerender_current)

    async def _rerender_current(self) -> None:
        if self.generating or self.conversation is None:
            return
        if not await self._load_conversation(self.conversation.id):
            await self._new_conversation()

    # ---------------------------------------------------------------------- models
    def _on_model_chosen(self, model: Any) -> None:
        self.call_after_refresh(self._focus_input)
        if not model:
            return
        model = str(model)
        self.settings.model = model
        self.settings.save()
        self.server_ready = True
        self.model_installed = True
        self._missing_notice_shown = False
        self._update_status()
        self._warmup_worker(model)
        self.notify(f"Using {model} now.", timeout=2)

    # -------------------------------------------------------------------- settings
    def _on_settings_saved(self, new_settings: Any) -> None:
        self.call_after_refresh(self._focus_input)
        if not isinstance(new_settings, Settings):
            return
        old_host = self.settings.host
        self.settings = new_settings
        self.engine.settings = new_settings
        self.settings.save()
        self.client.set_host(new_settings.host)
        self._update_topbar()
        self.notify("Settings saved.", timeout=2)
        if self.settings.host != old_host:
            self.server_ready = None
            self.model_installed = None
            self._startup_failure_shown = False
            self._update_status()
            self._startup_worker()

    # ---------------------------------------------------------------------- input
    async def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id != "input":
            return
        text = event.value.strip()
        if not text:
            return
        if self.generating:
            event.input.value = text
            self.notify("Hold on — she's still typing…", severity="warning", timeout=2)
            return
        event.input.value = ""
        await self._handle_user_text(text)

    @on(Button.Pressed, "#send")
    async def _send_pressed(self) -> None:
        if self.generating:
            return
        input_widget = self.query_one("#input", Input)
        text = input_widget.value.strip()
        if not text:
            return
        input_widget.value = ""
        await self._handle_user_text(text)

    async def _handle_user_text(self, text: str) -> None:
        if text.startswith("/"):
            await self._handle_command(text)
            return
        if self.conversation is None or self.store.get_conversation(self.conversation.id) is None:
            await self._new_conversation()

        self.generating = True
        self._set_busy(True)
        self._update_status()

        msg = self.store.add_message(self.conversation.id, "user", text)
        await self.chat.add_user(text, msg.created_at)

        heuristic_found = False
        if self.settings.auto_memory:
            for c in extract_heuristics(text):
                heuristic_found = True
                try:
                    self.store.add_memory(
                        c.category, c.content, key=c.key, importance=c.importance, source=c.source
                    )
                except ValueError:
                    pass

        if self.settings.typing_indicator:
            self._typing_card = await self.chat.add_typing(self.personality)
        self._reply_card = None
        self._generate_worker(self.conversation.id, self.personality, text, heuristic_found)

    # ------------------------------------------------------------------- commands
    async def _handle_command(self, text: str) -> None:
        parts = text.strip().split(maxsplit=1)
        cmd = parts[0].lower()
        if cmd in ("/exit", "/quit"):
            self.exit()
        elif cmd == "/help":
            self.push_screen(HelpScreen())
        elif cmd == "/personality":
            self.push_screen(
                PersonalityScreen(self.manager, self.personality.id),
                self._on_personality_screen_closed,
            )
        elif cmd in ("/models", "/model"):
            self.push_screen(ModelsScreen(self.client, self.settings), self._on_model_chosen)
        elif cmd == "/memory":
            self.push_screen(MemoryScreen(self.store))
        elif cmd == "/history":
            self.push_screen(
                HistoryScreen(
                    self.store, self.manager, self.conversation.id if self.conversation else None
                ),
                self._on_history_screen_closed,
            )
        elif cmd == "/settings":
            self.push_screen(SettingsScreen(self.settings), self._on_settings_saved)
        elif cmd == "/clear":
            self._discard_if_untouched()
            await self._new_conversation(
                notice="Fresh chat — she still remembers you, and earlier chats are safe in /history.",
                toast="Chat cleared.",
            )
        else:
            await self.chat.add_notice(f"Unknown command “{cmd}”. Type /help to see the list.")

    # -------------------------------------------------------------------- workers
    @work(thread=True, exclusive=True, group="reply")
    def _generate_worker(
        self, conv_id: int, personality: Personality, user_text: str, heuristic_found: bool = False
    ) -> None:
        parts: list[str] = []
        try:
            if not self.client.is_running():
                ok, note = self.client.ensure_server(30)
                if not ok:
                    raise OllamaUnavailable(note)
            stream = self.engine.stream_reply(personality, conv_id)
            if self.settings.stream:
                for chunk in stream:
                    parts.append(chunk)
                    self._post_to_ui(self._on_reply_chunk, chunk)
            else:
                for chunk in stream:
                    parts.append(chunk)
                self._post_to_ui(self._on_reply_chunk, "".join(parts))
            reply = "".join(parts).strip()
            if not reply:
                raise OllamaError(
                    "The model sent an empty reply. Try again, or choose a different model with /model."
                )
            reply = clean_reply(reply, user_text)
            saved = self.store.add_message(conv_id, "assistant", reply)
            self._post_to_ui(
                self._on_reply_done, reply, saved.created_at, personality, user_text, heuristic_found
            )
        except ModelMissing as exc:
            self._post_to_ui(self._on_reply_error, str(exc), True, False)
        except OllamaUnavailable as exc:
            self._post_to_ui(self._on_reply_error, str(exc), False, True)
        except OllamaError as exc:
            self._post_to_ui(self._on_reply_error, str(exc), False, False)
        except Exception as exc:  # never leave the UI stuck in "typing"
            self._post_to_ui(self._on_reply_error, f"Unexpected error: {exc}", False, False)

    async def _on_reply_chunk(self, chunk: str) -> None:
        if self._typing_card is not None:
            try:
                await self._typing_card.remove()
            except Exception:
                pass
            self._typing_card = None
        if not chunk:
            return
        if self._reply_card is None:
            self._reply_card = await self.chat.add_assistant("", self.personality, streaming=True)
        self._reply_card.append_chunk(chunk)
        self.chat.scroll_to_end()

    async def _on_reply_done(
        self,
        reply: str,
        timestamp: str,
        personality: Personality,
        user_text: str,
        heuristic_found: bool = False,
    ) -> None:
        if self._typing_card is not None:
            try:
                await self._typing_card.remove()
            except Exception:
                pass
            self._typing_card = None
        if self._reply_card is None:
            self._reply_card = await self.chat.add_assistant(reply, personality, timestamp=timestamp)
        else:
            self._reply_card.finish(reply)
        self.server_ready = True
        self.model_installed = True
        self._missing_notice_shown = False
        self._finish_generation()
        self.chat.scroll_to_end()
        # The local model's extractor is slow on CPU, so only call it when the instant
        # offline patterns found nothing in this message.
        if (
            self.settings.auto_memory
            and self.settings.smart_memory
            and not heuristic_found
            and len(user_text.strip()) >= 12
        ):
            self._smart_memory_worker(user_text, personality)

    async def _on_reply_error(
        self, error_text: str, model_missing: bool = False, server_down: bool = False
    ) -> None:
        if self._typing_card is not None:
            try:
                await self._typing_card.remove()
            except Exception:
                pass
            self._typing_card = None
        if self._reply_card is not None:
            try:
                await self._reply_card.remove()
            except Exception:
                pass
            self._reply_card = None
        if model_missing:
            self.server_ready = True
            self.model_installed = False
        if server_down:
            self.server_ready = False
        await self.chat.add_error(error_text)
        self._finish_generation()

    def _finish_generation(self) -> None:
        self.generating = False
        self._reply_card = None
        self._typing_card = None
        self._set_busy(False)
        self._update_status()

    @work(thread=True, exclusive=True, group="memory")
    def _smart_memory_worker(self, user_text: str, personality: Personality) -> None:
        try:
            candidates = self.engine.smart_extract(user_text, personality)
        except OllamaError:
            return
        except Exception:
            return
        if not candidates:
            return
        new_count = 0
        for c in candidates:
            try:
                _mem, created = self.store.add_memory(
                    c.category, c.content, key=c.key, importance=c.importance, source=c.source
                )
                if created:
                    new_count += 1
            except ValueError:
                continue
        if new_count:
            self._post_to_ui(self._after_memories_learned, new_count)

    def _after_memories_learned(self, new_count: int) -> None:
        if isinstance(self.screen, MemoryScreen):
            try:
                self.screen.refresh_memories()
            except Exception:
                pass
