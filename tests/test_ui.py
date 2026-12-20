"""Headless Textual UI tests for HimeApp (no network, fake Ollama client)."""

from __future__ import annotations

import os
import tempfile
import time
import unittest
from pathlib import Path

from textual.widgets import Button, DataTable, Input, OptionList, Select, Switch, TextArea

from himeai.config import Settings
from himeai.core.memory import MemoryStore
from himeai.core.ollama_client import ModelInfo, ModelMissing, OllamaUnavailable
from himeai.ui.screens import (
    ConfirmScreen,
    HelpScreen,
    HistoryScreen,
    MemoryEditScreen,
    MemoryScreen,
    ModelsScreen,
    PersonalityEditScreen,
    PersonalityScreen,
    SettingsScreen,
)
from himeai.ui.terminal import HimeApp
from himeai.ui.widgets import MessageCard, TypingCard


def plain(widget) -> str:
    rendered = widget.render()
    return getattr(rendered, "plain", str(rendered))


class UISmokeBase(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._old_home = os.environ.get("HIMEAI_HOME")
        self._tmp = tempfile.TemporaryDirectory(prefix="himeai-ui-")
        self.addCleanup(self._tmp.cleanup)
        os.environ["HIMEAI_HOME"] = self._tmp.name
        self.addCleanup(self._restore_home)

    def _restore_home(self) -> None:
        if self._old_home is None:
            os.environ.pop("HIMEAI_HOME", None)
        else:
            os.environ["HIMEAI_HOME"] = self._old_home

    def make_app(self, *, models: list[str] | None = None) -> HimeApp:
        app = HimeApp()
        model_names = models or ["qwen3:1.7b"]
        app.client.ensure_server = lambda wait_seconds=30.0: (True, "fake server")  # type: ignore[method-assign]
        app.client.is_running = lambda timeout=1.5: True  # type: ignore[method-assign]
        app.client.list_models = lambda: [  # type: ignore[method-assign]
            ModelInfo(name=m, size=1_400_000_000, parameter_size="1.7B") for m in sorted(model_names)
        ]
        app.client.preload_model = lambda model, keep_alive="30m": True  # type: ignore[method-assign]
        app.engine.smart_extract = lambda user_text, personality: []  # type: ignore[method-assign]
        return app

    async def wait_until(self, pilot, predicate, timeout: float = 4.0, label: str = "condition"):
        deadline = time.time() + timeout
        while time.time() < deadline:
            if predicate():
                return
            await pilot.pause(0.05)
        self.fail(f"Timed out waiting for {label}")

    async def wait_screen(self, pilot, screen_cls, label: str = "screen"):
        await self.wait_until(
            pilot,
            lambda: isinstance(pilot.app.screen, screen_cls) and getattr(pilot.app.screen, "ready", False),
            label=label,
        )

    async def close_first_run(self, pilot, app: HimeApp) -> None:
        await pilot.pause(0.2)
        if isinstance(app.screen, PersonalityScreen):
            await pilot.press("escape")
            await self.wait_until(
                pilot,
                lambda: len(app.screen_stack) == 1 and app.conversation is not None,
                label="picker close",
            )
        await self.wait_until(pilot, lambda: app.server_ready is True, label="server ready")

    async def open_personality_screen(self, pilot, app: HimeApp) -> None:
        await app._handle_command("/personality")
        await self.wait_screen(pilot, PersonalityScreen, "PersonalityScreen")
        await pilot.pause(0.1)

    async def send_chat(self, pilot, app: HimeApp, text: str) -> None:
        inp = app.query_one("#input", Input)
        inp.focus()
        await pilot.pause(0.02)
        inp.value = text
        await pilot.press("enter")
        await pilot.pause(0.02)


class StartupTests(UISmokeBase):
    async def test_first_run_picker_and_escape(self) -> None:
        app = self.make_app()
        async with app.run_test(size=(110, 36)) as pilot:
            await pilot.pause(0.2)
            self.assertIsInstance(app.screen, PersonalityScreen)
            self.assertTrue(app.settings.first_run)
            await pilot.press("escape")
            await self.wait_until(
                pilot,
                lambda: len(app.screen_stack) == 1 and app.conversation is not None,
                label="picker closed",
            )
            await self.wait_until(pilot, lambda: len(list(app.chat.query(MessageCard))) == 1, label="greeting")
            self.assertFalse(app.settings.first_run)
            self.assertEqual(app.personality.id, "yandere")
            self.assertFalse(Settings.load().first_run)
            await self.wait_until(pilot, lambda: app.server_ready is True, label="server ready")
            self.assertTrue(app.model_installed)

    async def test_resumes_last_conversation_on_startup(self) -> None:
        # Seed a previous session's database and config before the app boots.
        store = MemoryStore()
        conv = store.create_conversation("yandere")
        store.add_message(conv.id, "assistant", "Welcome back!")
        store.add_message(conv.id, "user", "I missed you")
        store.add_message(conv.id, "assistant", "I missed you too, baby.")
        store.close()
        Settings(first_run=False, personality_id="yandere").save()

        app = self.make_app()
        async with app.run_test(size=(110, 36)) as pilot:
            await self.wait_until(
                pilot,
                lambda: app.conversation is not None and len(list(app.chat.query(MessageCard))) >= 3,
                label="resumed conversation",
            )
            await pilot.pause(0.1)
            self.assertEqual(app.conversation.id, conv.id)
            self.assertNotIsInstance(app.screen, PersonalityScreen)
            bodies = [c.body_text for c in app.chat.query(MessageCard)]
            self.assertEqual(bodies, ["Welcome back!", "I missed you", "I missed you too, baby."])


class ChatTests(UISmokeBase):
    async def test_streams_reply_persists_and_learns(self) -> None:
        app = self.make_app()

        def _stream(personality, conv_id):
            for chunk in ["*crosses arms* ", "Missed you, ", "dummy."]:
                yield chunk

        async with app.run_test(size=(110, 36)) as pilot:
            await self.close_first_run(pilot, app)
            app.engine.stream_reply = _stream  # type: ignore[method-assign]
            await self.send_chat(pilot, app, "My name is Alex and I like coffee")
            await self.wait_until(
                pilot,
                lambda: len(app.store.get_messages(app.conversation.id)) >= 3 and app.generating is False,
                label="generation finished",
            )
            await pilot.pause(0.15)

            cards = list(app.chat.query(MessageCard))
            self.assertEqual(cards[-1].role, "assistant")
            # Stage direction is cleaned because the user didn't roleplay.
            self.assertEqual(cards[-1].body_text, "Missed you, dummy.")
            stored = app.store.get_messages(app.conversation.id)
            self.assertEqual([m.role for m in stored], ["assistant", "user", "assistant"])
            self.assertEqual(stored[-1].content, "Missed you, dummy.")
            self.assertFalse(app.query_one("#input", Input).disabled)
            # Heuristic memory extraction ran on the message.
            memory = app.store.search_memories("name coffee", 10)
            contents = " ".join(m.content for m in memory)
            self.assertIn("Alex", contents)
            self.assertIn("coffee", contents)

    async def test_streaming_shows_typing_indicator_and_chunks(self) -> None:
        app = self.make_app()

        def _slow_stream(personality, conv_id):
            for chunk in ["Hello ", "there, ", "cutie!"]:
                time.sleep(0.4)
                yield chunk

        async with app.run_test(size=(110, 36)) as pilot:
            await self.close_first_run(pilot, app)
            app.engine.stream_reply = _slow_stream  # type: ignore[method-assign]
            await self.send_chat(pilot, app, "hi")
            await self.wait_until(
                pilot, lambda: len(list(app.chat.query(TypingCard))) == 1, label="typing indicator"
            )
            self.assertTrue(app.query_one("#input", Input).disabled)
            self.assertTrue(app.generating)
            await self.wait_until(pilot, lambda: app.generating is False, label="reply done", timeout=6.0)
            await pilot.pause(0.15)
            self.assertEqual(len(list(app.chat.query(TypingCard))), 0)
            cards = list(app.chat.query(MessageCard))
            self.assertEqual(cards[-1].body_text, "Hello there, cutie!")

    async def test_model_missing_shows_error_and_recovers(self) -> None:
        app = self.make_app()

        def _missing(personality, conv_id):
            raise ModelMissing("qwen3:1.7b")
            yield ""  # pragma: no cover

        async with app.run_test(size=(110, 36)) as pilot:
            await self.close_first_run(pilot, app)
            app.engine.stream_reply = _missing  # type: ignore[method-assign]
            await self.send_chat(pilot, app, "hello")
            await self.wait_until(
                pilot, lambda: len(list(app.chat.query(".notice-error"))) == 1, label="error shown"
            )
            await self.wait_until(pilot, lambda: app.generating is False, label="error handled")
            await pilot.pause(0.15)
            self.assertEqual(len(list(app.chat.query(".notice-error"))), 1)
            self.assertFalse(app.query_one("#input", Input).disabled)
            self.assertFalse(app.model_installed)
            # The user's message is kept so they can retry after fixing the model.
            stored = app.store.get_messages(app.conversation.id)
            self.assertEqual([m.role for m in stored], ["assistant", "user"])

    async def test_smart_memory_only_runs_when_patterns_find_nothing(self) -> None:
        app = self.make_app()
        calls: list[str] = []

        def _smart(user_text, personality):
            calls.append(user_text)
            return []

        def _stream(personality, conv_id):
            yield "Okay."

        async with app.run_test(size=(110, 36)) as pilot:
            await self.close_first_run(pilot, app)
            app.engine.smart_extract = _smart  # type: ignore[method-assign]
            app.engine.stream_reply = _stream  # type: ignore[method-assign]

            # Heuristics catch this instantly, so the slow LLM extractor stays off.
            await self.send_chat(pilot, app, "My name is Alex and I like coffee")
            await self.wait_until(
                pilot,
                lambda: len(app.store.get_messages(app.conversation.id)) >= 3 and app.generating is False,
                label="first reply",
            )
            await pilot.pause(0.2)
            self.assertEqual(calls, [])
            self.assertIn("Alex", " ".join(m.content for m in app.store.list_memories()))

            # Nothing matched the patterns, so the model is asked to extract memories.
            await self.send_chat(pilot, app, "Clouds look really strange this evening, huh?")
            await self.wait_until(pilot, lambda: len(calls) == 1, label="smart extraction requested")
            self.assertEqual(calls[0], "Clouds look really strange this evening, huh?")

    async def test_empty_reply_is_reported(self) -> None:
        app = self.make_app()

        def _empty(personality, conv_id):
            return iter(())

        async with app.run_test(size=(110, 36)) as pilot:
            await self.close_first_run(pilot, app)
            app.engine.stream_reply = _empty  # type: ignore[method-assign]
            await self.send_chat(pilot, app, "hello?")
            await self.wait_until(
                pilot, lambda: len(list(app.chat.query(".notice-error"))) == 1, label="empty error shown"
            )
            await self.wait_until(pilot, lambda: app.generating is False, label="empty handled")
            await pilot.pause(0.15)
            self.assertEqual(len(list(app.chat.query(".notice-error"))), 1)
            self.assertFalse(app.query_one("#input", Input).disabled)


class CommandTests(UISmokeBase):
    async def test_help_and_unknown_command(self) -> None:
        app = self.make_app()
        async with app.run_test(size=(110, 36)) as pilot:
            await self.close_first_run(pilot, app)
            await app._handle_command("/help")
            await self.wait_screen(pilot, HelpScreen, "HelpScreen")
            await pilot.press("escape")
            await self.wait_until(pilot, lambda: len(app.screen_stack) == 1, label="help closed")
            await app._handle_command("/nonsense")
            await pilot.pause(0.1)
            self.assertEqual(len(list(app.chat.query(".notice"))), 1)

    async def test_personality_command_switches_girlfriend(self) -> None:
        app = self.make_app()
        async with app.run_test(size=(110, 36)) as pilot:
            await self.close_first_run(pilot, app)
            old_conv = app.conversation.id
            await self.open_personality_screen(pilot, app)
            screen = app.screen
            assert isinstance(screen, PersonalityScreen)
            ids = [p.id for p in screen.personalities]
            screen.query_one("#ps-list", OptionList).highlighted = ids.index("tsundere")
            await pilot.pause(0.1)
            await pilot.click("#choose")
            await self.wait_until(
                pilot,
                lambda: app.personality.id == "tsundere" and len(app.screen_stack) == 1,
                label="switch",
            )
            await self.wait_until(
                pilot, lambda: len(list(app.chat.query(MessageCard))) == 1, label="greeting shown"
            )
            await pilot.pause(0.1)
            self.assertEqual(app.settings.personality_id, "tsundere")
            self.assertEqual(Settings.load().personality_id, "tsundere")
            self.assertNotEqual(app.conversation.id, old_conv)
            self.assertIsNone(app.store.get_conversation(old_conv))
            self.assertEqual(list(app.chat.query(MessageCard))[0].speaker, "Rin")

    async def test_clear_starts_fresh_chat_but_keeps_memories(self) -> None:
        app = self.make_app()
        self.fake_stream(app, "Sure thing!")
        async with app.run_test(size=(110, 36)) as pilot:
            await self.close_first_run(pilot, app)
            app.store.add_memory("identity", "The user's name is Alex.", key="name", importance=5)
            await self.send_chat(pilot, app, "hello")
            await self.wait_until(
                pilot,
                lambda: len(app.store.get_messages(app.conversation.id)) >= 3 and app.generating is False,
                label="first reply",
            )
            first_conv = app.conversation.id
            await app._handle_command("/clear")
            await self.wait_until(pilot, lambda: app.conversation.id != first_conv, label="new conversation")
            await self.wait_until(
                pilot, lambda: len(list(app.chat.query(MessageCard))) == 1, label="fresh greeting only"
            )
            self.assertIsNotNone(app.store.get_conversation(first_conv))
            self.assertEqual(len(app.store.list_memories()), 1)
            self.assertEqual(app.store.get_messages(first_conv)[-1].content, "Sure thing!")

    async def test_memory_screen_add_edit_delete(self) -> None:
        app = self.make_app()
        async with app.run_test(size=(110, 36)) as pilot:
            await self.close_first_run(pilot, app)
            await app._handle_command("/memory")
            await self.wait_screen(pilot, MemoryScreen, "MemoryScreen")
            mem_screen = app.screen
            assert isinstance(mem_screen, MemoryScreen)
            self.assertTrue(mem_screen.query_one("#edit", Button).disabled)

            # Add
            await pilot.click("#add")
            await self.wait_screen(pilot, MemoryEditScreen, "add screen")
            app.screen.query_one("#m-content", Input).value = "The user's favorite drink is chai."
            await pilot.click("#save")
            await self.wait_screen(pilot, MemoryScreen, "back to memories")
            await pilot.pause(0.1)
            memories = app.store.list_memories()
            self.assertEqual(len(memories), 1)
            self.assertEqual(memories[0].content, "The user's favorite drink is chai.")
            self.assertEqual(memories[0].source, "manual")

            # Edit
            await pilot.click("#edit")
            await self.wait_screen(pilot, MemoryEditScreen, "edit screen")
            app.screen.query_one("#m-content", Input).value = "The user's favorite drink is matcha."
            app.screen.query_one("#m-importance", Select).value = 5
            await pilot.click("#save")
            await self.wait_screen(pilot, MemoryScreen, "back after edit")
            await pilot.pause(0.1)
            edited = app.store.list_memories()
            self.assertEqual(edited[0].content, "The user's favorite drink is matcha.")
            self.assertEqual(edited[0].importance, 5)

            # Empty content is rejected and keeps the editor open.
            await pilot.click("#add")
            await self.wait_screen(pilot, MemoryEditScreen, "add screen 2")
            await pilot.click("#save")
            await pilot.pause(0.1)
            self.assertIsInstance(app.screen, MemoryEditScreen)
            self.assertIn("empty", plain(app.screen.query_one("#m-error")).lower())
            await pilot.press("escape")
            await self.wait_screen(pilot, MemoryScreen, "back after invalid")

            # Delete
            await pilot.click("#delete")
            await self.wait_screen(pilot, ConfirmScreen, "confirm delete")
            await pilot.click("#confirm")
            await self.wait_until(pilot, lambda: len(app.store.list_memories()) == 0, label="memory deleted")
            await pilot.pause(0.1)
            self.assertIsInstance(app.screen, MemoryScreen)
            self.assertTrue(app.screen.query_one("#delete", Button).disabled)
            await pilot.press("escape")
            await self.wait_until(pilot, lambda: len(app.screen_stack) == 1, label="memory screen closed")

    def fake_stream(self, app: HimeApp, reply: str) -> None:
        def _stream(personality, conv_id):
            yield reply

        app.engine.stream_reply = _stream  # type: ignore[method-assign]


class PersonalityCrudTests(UISmokeBase):
    async def test_create_duplicate_edit_delete_custom(self) -> None:
        app = self.make_app()
        async with app.run_test(size=(110, 40)) as pilot:
            await self.close_first_run(pilot, app)
            await self.open_personality_screen(pilot, app)
            screen = app.screen
            assert isinstance(screen, PersonalityScreen)
            ids = [p.id for p in screen.personalities]
            self.assertEqual(
                ids, ["yandere", "tsundere", "mommy", "shy", "kuudere", "gothic", "mastermind"]
            )
            # Built-ins can't be deleted.
            self.assertTrue(screen.query_one("#delete", Button).disabled)
            self.assertFalse(screen.query_one("#edit", Button).disabled)

            # --- create
            await pilot.click("#new")
            await self.wait_screen(pilot, PersonalityEditScreen, "new screen")
            edit = app.screen
            assert isinstance(edit, PersonalityEditScreen)
            edit.query_one("#p-name", Input).value = "Nova"
            edit.query_one("#p-archetype", Input).value = "Space Cadet"
            edit.query_one("#p-prompt", TextArea).text = (
                "You are Nova, a curious space cadet girlfriend who loves stargazing, bad puns and "
                "sending voice notes about constellations. You tease gently and always ask about their day."
            )
            edit.query_one("#p-traits", Input).value = "curious, playful, dreamy"
            edit.query_one("#p-greeting", Input).value = "Ground control to my favorite human! 🚀"
            edit.query_one("#p-color", Input).value = "#66d9ff"
            await pilot.click("#save")
            await self.wait_screen(pilot, PersonalityScreen, "saved new")
            await pilot.pause(0.1)
            nova = app.manager.get("nova")
            self.assertIsNotNone(nova)
            assert nova is not None
            self.assertEqual(nova.name, "Nova")
            self.assertEqual(nova.traits, ["curious", "playful", "dreamy"])
            self.assertFalse(nova.builtin)
            self.assertEqual(app.screen.selected_id, "nova")
            self.assertTrue((Path(self._tmp.name) / "personalities" / "custom" / "nova.json").exists())

            # --- validation error keeps the editor open
            await pilot.click("#new")
            await self.wait_screen(pilot, PersonalityEditScreen, "new 2")
            app.screen.query_one("#p-name", Input).value = "Broken"
            await pilot.click("#save")
            await pilot.pause(0.1)
            self.assertIsInstance(app.screen, PersonalityEditScreen)
            self.assertTrue(plain(app.screen.query_one("#p-error")).strip())
            await pilot.press("escape")
            await self.wait_screen(pilot, PersonalityScreen, "back from error")

            # --- duplicate the selected custom personality
            await pilot.pause(0.05)
            await pilot.click("#duplicate")
            await self.wait_screen(pilot, PersonalityEditScreen, "dup screen")
            dup = app.screen
            assert isinstance(dup, PersonalityEditScreen)
            self.assertEqual(dup.query_one("#p-name", Input).value, "Nova Copy")
            await pilot.click("#save")
            await self.wait_screen(pilot, PersonalityScreen, "saved dup")
            await pilot.pause(0.1)
            all_ids = [p.id for p in app.manager.list()]
            self.assertIn("nova", all_ids)
            self.assertIn("nova-copy", all_ids)

            # --- delete the copy
            table = app.screen.query_one("#ps-list", OptionList)
            ps_ids = [p.id for p in app.screen.personalities]
            table.highlighted = ps_ids.index("nova-copy")
            await pilot.pause(0.1)
            self.assertFalse(app.screen.query_one("#delete", Button).disabled)
            await pilot.click("#delete")
            await self.wait_screen(pilot, ConfirmScreen, "confirm delete")
            await pilot.click("#confirm")
            await self.wait_until(pilot, lambda: app.manager.get("nova-copy") is None, label="custom deleted")
            await pilot.pause(0.1)
            self.assertIsInstance(app.screen, PersonalityScreen)
            self.assertIsNotNone(app.manager.get("nova"))

            # --- edit the remaining custom personality and then choose it
            ps_ids = [p.id for p in app.screen.personalities]
            app.screen.query_one("#ps-list", OptionList).highlighted = ps_ids.index("nova")
            await pilot.pause(0.1)
            await pilot.click("#edit")
            await self.wait_screen(pilot, PersonalityEditScreen, "edit custom")
            app.screen.query_one("#p-tagline", Input).value = "Lost among the stars, found in your arms."
            await pilot.click("#save")
            await self.wait_screen(pilot, PersonalityScreen, "saved edit")
            await pilot.pause(0.1)
            updated = app.manager.get("nova")
            assert updated is not None
            self.assertEqual(updated.tagline, "Lost among the stars, found in your arms.")
            await pilot.click("#choose")
            await self.wait_until(
                pilot,
                lambda: app.personality.id == "nova" and len(app.screen_stack) == 1,
                label="custom active",
            )
            await self.wait_until(
                pilot, lambda: len(list(app.chat.query(MessageCard))) == 1, label="nova greeting"
            )
            await pilot.pause(0.1)
            self.assertEqual(app.settings.personality_id, "nova")
            # Truly different personality prompt reached the engine and the greeting is hers.
            messages = app.engine.build_messages(app.personality, app.conversation.id)
            self.assertIn("curious space cadet girlfriend", messages[0]["content"])
            self.assertEqual(
                list(app.chat.query(MessageCard))[0].body_text,
                "Ground control to my favorite human! 🚀",
            )


class HistoryTests(UISmokeBase):
    async def test_history_reopen_delete_and_clear(self) -> None:
        app = self.make_app()

        def _stream(personality, conv_id):
            last_user = next(
                (m.content for m in reversed(app.store.get_messages(conv_id)) if m.role == "user"), ""
            )
            yield f"Reply to {last_user}!"

        app.engine.stream_reply = _stream  # type: ignore[method-assign]
        async with app.run_test(size=(110, 36)) as pilot:
            await self.close_first_run(pilot, app)
            # Chat once in the current conversation.
            await self.send_chat(pilot, app, "first chat")
            await self.wait_until(
                pilot,
                lambda: len(app.store.get_messages(app.conversation.id)) >= 3 and app.generating is False,
                label="first reply",
            )
            first_conv = app.conversation.id

            # Start a second chat and chat there.
            await app._handle_command("/clear")
            await self.wait_until(pilot, lambda: app.conversation.id != first_conv, label="second conversation")
            await pilot.pause(0.1)
            app.engine.stream_reply = _stream  # type: ignore[method-assign]
            await self.send_chat(pilot, app, "second chat")
            await self.wait_until(
                pilot,
                lambda: len(app.store.get_messages(app.conversation.id)) >= 3 and app.generating is False,
                label="second reply",
            )
            second_conv = app.conversation.id
            self.assertEqual(len(app.store.list_conversations()), 2)

            # Open history, pick the older conversation and reopen it.
            await app._handle_command("/history")
            await self.wait_screen(pilot, HistoryScreen, "HistoryScreen")
            hist = app.screen
            assert isinstance(hist, HistoryScreen)
            order = [c.id for c in hist.conversations]
            self.assertEqual(order, [second_conv, first_conv])
            hist.query_one("#history-table", DataTable).move_cursor(
                row=order.index(first_conv), column=0, animate=False
            )
            await pilot.pause(0.1)
            await pilot.click("#open")
            await self.wait_until(
                pilot,
                lambda: app.conversation.id == first_conv and len(app.screen_stack) == 1,
                label="reopened",
            )
            await self.wait_until(
                pilot,
                lambda: "Reply to first chat!" in [c.body_text for c in app.chat.query(MessageCard)],
                label="history rendered",
            )
            bodies = [c.body_text for c in app.chat.query(MessageCard)]
            self.assertIn("first chat", bodies)
            self.assertNotIn("Reply to second chat!", bodies)

            # Delete the active conversation from history, then close the screen.
            await app._handle_command("/history")
            await self.wait_screen(pilot, HistoryScreen, "HistoryScreen 2")
            hist = app.screen
            assert isinstance(hist, HistoryScreen)
            order = [c.id for c in hist.conversations]
            hist.query_one("#history-table", DataTable).move_cursor(
                row=order.index(first_conv), column=0, animate=False
            )
            await pilot.pause(0.1)
            await pilot.click("#delete")
            await self.wait_screen(pilot, ConfirmScreen, "confirm conv delete")
            await pilot.click("#confirm")
            await self.wait_until(pilot, lambda: app.store.get_conversation(first_conv) is None, label="conv deleted")
            await pilot.pause(0.1)
            self.assertEqual(len(app.store.list_conversations()), 1)
            await pilot.press("escape")
            await self.wait_until(pilot, lambda: len(app.screen_stack) == 1, label="history closed")
            await self.wait_until(
                pilot,
                lambda: app.conversation is not None and app.conversation.id != first_conv,
                label="fresh chat",
            )
            await self.wait_until(
                pilot, lambda: len(list(app.chat.query(MessageCard))) == 1, label="fresh greeting"
            )
            await pilot.pause(0.1)
            self.assertEqual(app.conversation.personality_id, app.personality.id)


class SettingsAndModelsTests(UISmokeBase):
    async def test_settings_validation_and_save(self) -> None:
        app = self.make_app()
        async with app.run_test(size=(110, 40)) as pilot:
            await self.close_first_run(pilot, app)
            await app._handle_command("/settings")
            await self.wait_screen(pilot, SettingsScreen, "SettingsScreen")
            screen = app.screen
            assert isinstance(screen, SettingsScreen)
            # Invalid temperature is rejected
            screen.query_one("#s-temp", Input).value = "9"
            await pilot.click("#save")
            await pilot.pause(0.1)
            self.assertIsInstance(app.screen, SettingsScreen)
            self.assertIn("between 0.0 and 1.5", plain(app.screen.query_one("#s-error")))
            # Valid changes
            app.screen.query_one("#s-temp", Input).value = "0.55"
            app.screen.query_one("#s-max-tokens", Select).value = 320
            app.screen.query_one("#s-num-ctx", Select).value = 2048
            app.screen.query_one("#s-history", Select).value = 24
            app.screen.query_one("#s-memory-limit", Select).value = 8
            app.screen.query_one("#s-stream", Switch).value = False
            app.screen.query_one("#s-typing", Switch).value = False
            app.screen.query_one("#s-smart-memory", Switch).value = False
            await pilot.click("#save")
            await self.wait_until(pilot, lambda: len(app.screen_stack) == 1, label="settings closed")
            await pilot.pause(0.1)
            self.assertEqual(app.settings.temperature, 0.55)
            self.assertEqual(app.settings.max_tokens, 320)
            self.assertEqual(app.settings.num_ctx, 2048)
            self.assertEqual(app.settings.history_messages, 24)
            self.assertEqual(app.settings.memory_limit, 8)
            self.assertFalse(app.settings.stream)
            self.assertFalse(app.settings.typing_indicator)
            self.assertFalse(app.settings.smart_memory)
            self.assertIs(app.engine.settings, app.settings)
            saved = Settings.load()
            self.assertEqual(saved.temperature, 0.55)
            self.assertEqual(saved.max_tokens, 320)
            self.assertFalse(saved.stream)
            self.assertEqual(app.engine.select_history([]), [])

    async def test_models_screen_lists_and_selects(self) -> None:
        app = self.make_app(models=["qwen3:1.7b", "gemma3:1b"])
        async with app.run_test(size=(110, 36)) as pilot:
            await self.close_first_run(pilot, app)
            await app._handle_command("/model")
            await self.wait_screen(pilot, ModelsScreen, "ModelsScreen")
            ms = app.screen
            assert isinstance(ms, ModelsScreen)
            await self.wait_until(pilot, lambda: len(ms.models) == 2, label="models listed")
            await pilot.pause(0.1)
            names = [m.name for m in ms.models]
            self.assertEqual(names, ["gemma3:1b", "qwen3:1.7b"])
            table = ms.query_one("#models-table", DataTable)
            table.move_cursor(row=names.index("gemma3:1b"), column=0, animate=False)
            await pilot.pause(0.05)
            # Invalid pull name is rejected without leaving the screen
            ms.query_one("#pull-input", Input).value = "bad name"
            await pilot.click("#pull-btn")
            await pilot.pause(0.05)
            self.assertIsInstance(app.screen, ModelsScreen)
            self.assertFalse(ms.pulling)
            self.assertIn("can't contain spaces", plain(ms.query_one("#models-status")))
            await pilot.click("#use-btn")
            await self.wait_until(
                pilot,
                lambda: len(app.screen_stack) == 1 and app.settings.model == "gemma3:1b",
                label="model chosen",
            )
            self.assertEqual(Settings.load().model, "gemma3:1b")
            self.assertTrue(app.model_installed)

    async def test_models_screen_handles_server_error(self) -> None:
        app = self.make_app()
        async with app.run_test(size=(110, 36)) as pilot:
            await self.close_first_run(pilot, app)

            def _boom():
                raise OllamaUnavailable("Can't reach Ollama at http://127.0.0.1:11434.")

            app.client.list_models = _boom  # type: ignore[method-assign]
            await app._handle_command("/models")
            await self.wait_screen(pilot, ModelsScreen, "ModelsScreen")
            ms = app.screen
            assert isinstance(ms, ModelsScreen)
            await self.wait_until(
                pilot,
                lambda: "Can't reach Ollama" in plain(ms.query_one("#models-status")),
                label="error applied",
            )
            await pilot.pause(0.1)
            self.assertTrue(ms.query_one("#use-btn", Button).disabled)
            self.assertEqual(ms.models, [])
            await pilot.press("escape")
            await self.wait_until(pilot, lambda: len(app.screen_stack) == 1, label="closed")


if __name__ == "__main__":
    unittest.main()
