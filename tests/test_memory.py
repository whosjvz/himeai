import tempfile
import unittest
from pathlib import Path

from himeai.core.memory import CATEGORIES, MemoryStore, tokenize


class MemoryStoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = MemoryStore(Path(self.tmp.name) / "test.db")

    def tearDown(self):
        self.store.close()
        self.tmp.cleanup()

    def test_add_list_update_delete(self):
        mem, created = self.store.add_memory("identity", "The user's name is Alex.", key="name", importance=5)
        self.assertTrue(created)
        self.assertEqual(mem.category, "identity")
        self.assertEqual(self.store.count_memories(), 1)

        updated = self.store.update_memory(mem.id, content="The user's name is Alexander.", category="identity", importance=4)
        self.assertEqual(updated.content, "The user's name is Alexander.")
        self.assertEqual(updated.importance, 4)
        self.assertEqual(updated.key, "name")
        self.assertTrue(self.store.delete_memory(mem.id))
        self.assertFalse(self.store.delete_memory(mem.id))
        self.assertEqual(self.store.list_memories(), [])

    def test_dedupe_by_key_and_content(self):
        m1, created1 = self.store.add_memory("identity", "The user's name is Alex.", key="name", importance=4)
        m2, created2 = self.store.add_memory("identity", "The user's name is Alexander.", key="name", importance=5)
        self.assertTrue(created1)
        self.assertFalse(created2)
        self.assertEqual(m1.id, m2.id)
        self.assertEqual(m2.content, "The user's name is Alexander.")
        self.assertEqual(m2.importance, 5)
        self.assertEqual(self.store.count_memories(), 1)

        m3, c3 = self.store.add_memory("interest", "The user likes coffee.", importance=3)
        m4, c4 = self.store.add_memory("interest", "the user likes COFFEE.", importance=4)
        self.assertTrue(c3)
        self.assertFalse(c4)
        self.assertEqual(m3.id, m4.id)
        self.assertEqual(m4.importance, 4)
        self.assertEqual(self.store.count_memories(), 2)

    def test_same_key_merges_across_categories(self):
        m1, c1 = self.store.add_memory("preference", "The user's favorite drink is chai.", key="favorite_drink", importance=3)
        m2, c2 = self.store.add_memory("fact", "The user's favorite drink is chai tea.", key="favorite_drink", importance=4)
        self.assertTrue(c1)
        self.assertFalse(c2)
        self.assertEqual(m1.id, m2.id)
        self.assertEqual(m2.content, "The user's favorite drink is chai tea.")
        self.assertEqual(m2.importance, 4)
        # The more specific category survives a generic "fact" update...
        self.assertEqual(m2.category, "preference")
        # ...but a more specific incoming category replaces a generic one.
        m3, _ = self.store.add_memory("interest", "The user's favorite drink is chai.", key="favorite_drink", importance=3)
        self.assertEqual(m3.category, "interest")
        self.assertEqual(self.store.count_memories(), 1)

    def test_unknown_category_becomes_fact(self):
        mem, _ = self.store.add_memory("nonsense", "The user has a bike.")
        self.assertEqual(mem.category, "fact")
        self.assertIn(mem.category, CATEGORIES)

    def test_search_ranks_relevant_and_identity(self):
        self.store.add_memory("identity", "The user's name is Alex.", key="name", importance=5)
        self.store.add_memory("interest", "The user likes pour-over coffee.", importance=3)
        self.store.add_memory("fact", "The user has a cat named Luna.", key="pet", importance=4)
        self.store.add_memory("hobby", "The user enjoys bouldering.", importance=3)

        results = self.store.search_memories("I just made myself a coffee", limit=2)
        self.assertEqual(len(results), 2)
        self.assertTrue(any("coffee" in m.content for m in results))

        # Even an unrelated query keeps the name in the top results.
        results2 = self.store.search_memories("what should we do tonight", limit=2)
        self.assertTrue(any(m.key == "name" for m in results2))

        luna = self.store.search_memories("how is luna doing", limit=1)
        self.assertIn("Luna", luna[0].content)
        self.assertEqual(self.store.search_memories("coffee", limit=0), [])
        self.assertEqual(len(self.store.search_memories("", limit=3)), 3)

    def test_conversations_and_messages_lifecycle(self):
        conv = self.store.create_conversation("yandere")
        self.assertEqual(conv.title, "New chat")
        self.assertEqual(conv.message_count, 0)

        self.store.add_message(conv.id, "assistant", "Welcome!")
        msg = self.store.add_message(conv.id, "user", "Hello there, this is my first message about games")
        self.assertEqual(msg.role, "user")
        conv2 = self.store.get_conversation(conv.id)
        self.assertEqual(conv2.message_count, 2)
        self.assertTrue(conv2.title.startswith("Hello there"))
        self.assertLessEqual(len(conv2.title), 48)

        msgs = self.store.get_messages(conv.id)
        self.assertEqual([m.role for m in msgs], ["assistant", "user"])

        conv_other = self.store.create_conversation("shy")
        self.store.add_message(conv_other.id, "user", "hi")
        latest_yandere = self.store.get_latest_conversation("yandere")
        self.assertEqual(latest_yandere.id, conv.id)
        latest_any = self.store.get_latest_conversation()
        self.assertEqual(latest_any.id, conv_other.id)
        self.assertEqual(len(self.store.list_conversations()), 2)

        # Empty messages are rejected.
        with self.assertRaises(ValueError):
            self.store.add_message(conv.id, "user", "   ")
        # Empty memories are rejected.
        with self.assertRaises(ValueError):
            self.store.add_memory("fact", "   ")

        self.assertTrue(self.store.delete_conversation(conv.id))
        self.assertEqual(self.store.get_messages(conv.id), [])
        # Deleting the other conversation too leaves nothing dangling.
        self.store.delete_conversation(conv_other.id)
        self.assertIsNone(self.store.get_latest_conversation())

    def test_persistence_across_reopen(self):
        self.store.add_memory("identity", "The user's name is Sam.", key="name", importance=5)
        conv = self.store.create_conversation("kuudere")
        self.store.add_message(conv.id, "user", "Remember this")
        self.store.close()

        self.store = MemoryStore(Path(self.tmp.name) / "test.db")
        self.assertEqual(self.store.count_memories(), 1)
        self.assertEqual(self.store.list_memories()[0].content, "The user's name is Sam.")
        self.assertEqual(self.store.get_messages(conv.id)[0].content, "Remember this")

    def test_tokenize(self):
        tokens = tokenize("I really love playing games with friends!")
        self.assertIn("love", tokens)
        self.assertIn("game", tokens)
        self.assertNotIn("i", tokens)
        self.assertIn("咖啡", tokenize("我喜欢喝咖啡"))
        self.assertIn("喜欢", tokenize("我喜欢喝咖啡"))


if __name__ == "__main__":
    unittest.main()
