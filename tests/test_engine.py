import tempfile
import unittest
from pathlib import Path

from himeai.config import Settings
from himeai.core.conversation import ConversationEngine, _extract_json, clean_reply
from himeai.core.memory import MemoryStore
from himeai.core.ollama_client import ModelInfo, OllamaClient, model_matches, normalize_model_name
from himeai.core.personality import Personality


class FakeClient:
    def __init__(self, reply="Hello!", smart_json='{"memories": []}'):
        self.reply = reply
        self.smart_json = smart_json
        self.stream_calls = []
        self.complete_calls = []

    def chat_stream(self, messages, model, **kwargs):
        self.stream_calls.append({"messages": messages, "model": model, "kwargs": kwargs})
        yield from [self.reply[i:i + 3] for i in range(0, len(self.reply), 3)]

    def chat_complete(self, messages, model, **kwargs):
        self.complete_calls.append({"messages": messages, "model": model, "kwargs": kwargs})
        return self.smart_json


def make_personality():
    return Personality(
        id="tester",
        name="Tessa",
        archetype="Test Girlfriend",
        prompt="You are Tessa, a warm and witty test girlfriend who teases gently and cares deeply.",
        description="A test character.",
        traits=["warm", "witty"],
        greeting="Hey you!",
        examples=[{"user": "hi", "assistant": "Hey, you made it. 😊"}],
        color="#ff7eb6",
        builtin=False,
    )


class EngineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = MemoryStore(Path(self.tmp.name) / "test.db")
        self.settings = Settings(model="qwen3:1.7b", history_messages=8, memory_limit=6)
        self.client = FakeClient()
        self.engine = ConversationEngine(self.client, self.store, self.settings)
        self.personality = make_personality()
        self.conv = self.store.create_conversation("tester")

    def tearDown(self):
        self.store.close()
        self.tmp.cleanup()

    def test_system_prompt_and_memories(self):
        self.store.add_memory("identity", "The user's name is Alex.", key="name", importance=5)
        self.store.add_memory("interest", "The user likes pour-over coffee.", importance=3)
        self.store.add_memory("fact", "The user has a cat named Luna.", key="pet", importance=4)
        for i in range(10):
            self.store.add_memory("fact", f"Filler memory number {i} about nothing in particular.", importance=1)
        self.store.add_message(self.conv.id, "assistant", "Hey you!")
        self.store.add_message(self.conv.id, "user", "I made coffee and Luna is sleeping on me.")

        messages = self.engine.build_messages(self.personality, self.conv.id)
        self.assertEqual(messages[0]["role"], "system")
        self.assertEqual(messages[-1]["role"], "user")
        system = messages[0]["content"]
        self.assertIn("Tessa", system)
        self.assertIn("Test Girlfriend", system)
        self.assertIn("warm and witty test girlfriend", system)
        self.assertIn("The user's name is Alex.", system)
        self.assertIn("coffee", system)
        self.assertIn("How you text", system)
        self.assertIn("Never call yourself an AI", system)
        self.assertIn("Your voice", system)
        self.assertNotIn("Filler memory number 0", system)
        # The greeting is a leading assistant message and is not sent as context.
        self.assertEqual([m["role"] for m in messages[1:]], ["user"])

    def test_empty_conversation(self):
        messages = self.engine.build_messages(self.personality, self.conv.id)
        self.assertEqual(len(messages), 1)
        self.assertEqual(messages[0]["role"], "system")
        self.assertIn("don't know much about them yet", messages[0]["content"])

    def test_history_is_bounded(self):
        self.settings.history_messages = 4
        for i in range(12):
            self.store.add_message(self.conv.id, "user", f"user message {i}")
            self.store.add_message(self.conv.id, "assistant", f"assistant reply {i}")
        self.store.add_message(self.conv.id, "user", "latest user message")
        messages = self.engine.build_messages(self.personality, self.conv.id)
        history = messages[1:]
        self.assertLessEqual(len(history), 4)
        self.assertEqual(history[-1]["content"], "latest user message")
        self.assertEqual(history[0]["role"], "user")
        # The previous assistant reply comes right before the latest user message.
        self.assertEqual(history[-2]["role"], "assistant")

    def test_char_budget_limits_history(self):
        self.settings.history_messages = 50
        self.settings.num_ctx = 1024  # char budget = 2252
        for i in range(10):
            self.store.add_message(self.conv.id, "user", f"u{i} " + "x" * 500)
            self.store.add_message(self.conv.id, "assistant", f"a{i} " + "y" * 500)
        self.store.add_message(self.conv.id, "user", "final question")
        messages = self.engine.build_messages(self.personality, self.conv.id)
        history = messages[1:]
        self.assertLess(len(history), 10)
        self.assertEqual(history[-1]["content"], "final question")

    def test_stream_reply_sets_options_and_think_flag(self):
        self.store.add_message(self.conv.id, "user", "hello")
        chunks = list(self.engine.stream_reply(self.personality, self.conv.id))
        self.assertEqual("".join(chunks), "Hello!")
        call = self.client.stream_calls[0]
        self.assertEqual(call["model"], "qwen3:1.7b")
        self.assertIs(call["kwargs"]["think"], False)
        self.assertEqual(call["kwargs"]["options"]["num_ctx"], 4096)
        self.assertEqual(call["kwargs"]["options"]["num_predict"], 220)
        self.assertEqual(call["messages"][0]["role"], "system")

        # Non-Qwen3 models do not receive the think parameter.
        self.settings.model = "gemma3:1b"
        list(self.engine.stream_reply(self.personality, self.conv.id))
        self.assertIsNone(self.client.stream_calls[1]["kwargs"]["think"])

    def test_smart_extract_parses_and_sanitizes(self):
        self.client.smart_json = (
            '```json\n{"memories": ['
            '{"category": "identity", "key": "name", "content": "I\'m Alex", "importance": 5},'
            '{"category": "interest", "key": "", "content": "They love sushi", "importance": 3},'
            '{"category": "event", "content": "bad question?", "importance": 3}'
            ']}\n```'
        )
        cands = self.engine.smart_extract("Hi, I'm Alex and I absolutely love sushi!", self.personality)
        self.assertEqual([c.content for c in cands], ["The user is Alex.", "The user loves sushi."])
        call = self.client.complete_calls[0]
        self.assertEqual(call["model"], "qwen3:1.7b")
        self.assertIs(call["kwargs"]["think"], False)
        self.assertEqual(call["kwargs"]["fmt"]["required"], ["memories"])
        self.assertEqual(len(call["messages"]), 2)
        self.assertIn("Existing memories", call["messages"][1]["content"])

        # Too-short messages skip the LLM call entirely.
        self.client.complete_calls.clear()
        self.assertEqual(self.engine.smart_extract("ok", self.personality), [])
        self.assertEqual(self.client.complete_calls, [])

    def test_smart_extract_handles_garbage(self):
        self.client.smart_json = "not json at all"
        self.assertEqual(self.engine.smart_extract("I really like tea and books.", self.personality), [])

    def test_smart_extract_drops_persona_name_and_noise(self):
        # "Tessa" is the persona; the model must not record her name as the user's name.
        self.client.smart_json = (
            '{"memories": ['
            '{"category": "fact", "key": "name", "content": "The user\'s name is Tessa.", "importance": 5},'
            '{"category": "interest", "key": "", "content": "The user likes to drink.", "importance": 3},'
            '{"category": "interest", "key": "favorite_drink", "content": "The user\'s favorite drink is chai.", "importance": 4}'
            ']}'
        )
        cands = self.engine.smart_extract("I had chai today after a long shift.", self.personality)
        self.assertEqual([c.content for c in cands], ["The user's favorite drink is chai."])
        # A genuinely different user name is kept.
        self.client.smart_json = (
            '{"memories": [{"category": "identity", "key": "name", "content": "The user\'s name is Sam.", "importance": 5}]}'
        )
        cands = self.engine.smart_extract("My name is Sam, nice to meet you.", self.personality)
        self.assertEqual([c.content for c in cands], ["The user's name is Sam."])

    def test_extract_json_variants(self):
        self.assertEqual(_extract_json('```json\n{"a": 1}\n```'), {"a": 1})
        self.assertEqual(_extract_json("Sure! [1, 2, 3] hope that helps"), [1, 2, 3])
        self.assertIsNone(_extract_json(""))
        self.assertIsNone(_extract_json("{broken"))

    def test_clean_reply_strips_stage_directions(self):
        self.assertEqual(clean_reply("*crosses arms* Hmph. Fine.", "hi"), "Hmph. Fine.")
        self.assertEqual(clean_reply("(blushes) Oh… hi!", "hi"), "Oh… hi!")
        self.assertEqual(clean_reply("*smiles*\nYou're back!", "hi"), "You're back!")
        self.assertEqual(clean_reply("I'm *so* tired", "hi"), "I'm *so* tired")
        self.assertEqual(clean_reply("Hey *waves hand* you", "hi"), "Hey you")

    def test_clean_reply_keeps_actions_when_user_roleplays(self):
        reply = "*hugs you tightly* I missed you!"
        self.assertEqual(clean_reply(reply, "*hugs you* hi"), reply.strip())

    def test_clean_reply_never_empties_the_message(self):
        self.assertEqual(clean_reply("*smiles*", "hi"), "*smiles*")
        self.assertEqual(clean_reply("", "hi"), "")

    def test_putting_it_all_together(self):
        # Heuristic extraction + store + prompt build
        from himeai.core.extractor import extract_heuristics
        self.store.add_message(self.conv.id, "user", "My name is Alex and I love pour-over coffee.")
        for c in extract_heuristics("My name is Alex and I love pour-over coffee."):
            self.store.add_memory(c.category, c.content, key=c.key, importance=c.importance, source=c.source)
        self.store.add_message(self.conv.id, "assistant", "Alex! Coffee person, I see.")
        self.store.add_message(self.conv.id, "user", "what do you remember about me?")
        system = self.engine.build_messages(self.personality, self.conv.id)[0]["content"]
        self.assertIn("The user's name is Alex.", system)
        self.assertIn("pour-over coffee", system)


class OllamaHelpersTests(unittest.TestCase):
    def test_model_helpers(self):
        self.assertEqual(normalize_model_name("qwen3:1.7b"), "qwen3:1.7b")
        self.assertEqual(normalize_model_name("gemma3"), "gemma3:latest")
        self.assertEqual(normalize_model_name("localhost:5000/library/foo"), "localhost:5000/library/foo:latest")
        self.assertTrue(model_matches("gemma3", "gemma3:latest"))
        self.assertFalse(model_matches("gemma3:1b", "gemma3:4b"))

    def test_model_info_sizes(self):
        m = ModelInfo(name="qwen3:1.7b", size=1_400_000_000, parameter_size="1.7B")
        self.assertEqual(m.params_billions, 1.7)
        self.assertTrue(m.is_small)
        self.assertEqual(m.size_label, "1.3 GB")
        big = ModelInfo(name="llama3:8b", parameter_size="8.0B")
        self.assertFalse(big.is_small)
        unknown = ModelInfo(name="mystery:7b")
        self.assertEqual(unknown.params_billions, 7.0)
        self.assertFalse(unknown.is_small)
        self.assertTrue(ModelInfo(name="mystery").is_small)

    def test_client_defaults(self):
        c = OllamaClient("127.0.0.1:11434")
        self.assertEqual(c.host, "http://127.0.0.1:11434")
        c.set_host("localhost:12345/")
        self.assertEqual(c.host, "http://localhost:12345")
        self.assertTrue(c.is_local())


if __name__ == "__main__":
    unittest.main()
