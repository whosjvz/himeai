import shutil
import tempfile
import unittest
from pathlib import Path

from himeai.config import BUILTIN_PERSONALITY_DIR
from himeai.core.personality import Personality, PersonalityError, PersonalityManager, slugify


class PersonalityTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.builtin_dir = root / "builtin"
        self.custom_dir = root / "custom"
        shutil.copytree(BUILTIN_PERSONALITY_DIR, self.builtin_dir, ignore=shutil.ignore_patterns("custom"))
        (self.builtin_dir / "custom").mkdir(exist_ok=True)
        self.mgr = PersonalityManager(self.builtin_dir, self.custom_dir)

    def tearDown(self):
        self.tmp.cleanup()

    def test_builtin_presets_are_distinct(self):
        items = self.mgr.list()
        expected = ["yandere", "tsundere", "mommy", "shy", "kuudere", "gothic", "mastermind"]
        self.assertEqual([p.id for p in items], expected)
        self.assertEqual(self.mgr.load_errors, [])
        for p in items:
            self.assertTrue(p.builtin)
            self.assertTrue(p.name and p.archetype and p.greeting and p.description)
            self.assertGreaterEqual(len(p.prompt), 200)
            self.assertGreaterEqual(len(p.traits), 3)
            self.assertGreaterEqual(len(p.examples), 2)
            self.assertRegex(p.color, r"^#[0-9a-f]{6}$")
            self.assertEqual(p.validate(), [])
        # Different names, colors, prompts, openers - not just renamed copies.
        count = len(expected)
        self.assertEqual(len({p.name for p in items}), count)
        self.assertEqual(len({p.color for p in items}), count)
        self.assertEqual(len({p.prompt for p in items}), count)
        self.assertEqual(len({p.greeting for p in items}), count)
        self.assertEqual(len({p.prompt[:60] for p in items}), count)

    def test_mastermind_preset_has_boundaries(self):
        vivian = self.mgr.get("mastermind")
        self.assertIsNotNone(vivian)
        assert vivian is not None
        self.assertEqual(vivian.name, "Vivian")
        self.assertEqual(vivian.archetype, "Mastermind")
        # The controlling/manipulative act must stay fictional and boundaried.
        low = vivian.prompt.lower()
        self.assertIn("fictional roleplay", low)
        self.assertIn("boundary", low)
        self.assertIn("never threatening", low)
        self.assertIn("respect it", low)

    def test_custom_crud_and_persistence(self):
        p = self.mgr.create_custom(
            "Nova",
            "Space Cadet",
            "You are Nova, an excitable space cadet girlfriend who talks about stars and alien snacks.",
            description="A cosmic dork.",
            traits=["curious", "excitable"],
            emoji="🚀",
            color="#33ddff",
            greeting="Mission control, I found a cute one!",
        )
        self.assertFalse(p.builtin)
        self.assertEqual(p.id, "nova")
        self.assertTrue((self.custom_dir / "nova.json").exists())

        # New manager instance loads it from disk; built-ins come first.
        mgr2 = PersonalityManager(self.builtin_dir, self.custom_dir)
        ids = [x.id for x in mgr2.list()]
        self.assertEqual(ids[-1], "nova")
        loaded = mgr2.get("nova")
        self.assertEqual(loaded.archetype, "Space Cadet")
        self.assertEqual(loaded.traits, ["curious", "excitable"])
        self.assertEqual(loaded.color, "#33ddff")

        loaded.name = "Nova Prime"
        loaded.prompt += " You always end with a silly space fact."
        mgr2.save(loaded)
        self.assertEqual(mgr2.get("nova").name, "Nova Prime")

        # Same name creates a unique id instead of overwriting.
        other = mgr2.create_custom("Nova Prime", "Clone", "You are a clone personality with a distinct prompt for testing.")
        self.assertNotEqual(other.id, "nova")
        self.assertEqual(len([x for x in mgr2.list() if not x.builtin]), 2)

        mgr2.delete(mgr2.get("nova"))
        self.assertIsNone(mgr2.get("nova"))
        self.assertIsNotNone(mgr2.get("nova-prime"))

    def test_duplicate_slug_ids_are_disambiguated(self):
        a = self.mgr.create_custom("My Girl!", "A", "You are the first custom personality with a valid prompt text.")
        b = self.mgr.create_custom("My Girl!", "B", "You are the second custom personality with a valid prompt text.")
        self.assertEqual(a.id, "my-girl")
        self.assertEqual(b.id, "my-girl-2")
        self.assertEqual(slugify("  ♥  "), "custom")

    def test_builtin_edit_in_place_and_delete_protection(self):
        p = self.mgr.get("yandere")
        original_name = p.name
        p.name = "Yuki Renamed"
        self.mgr.save(p)
        self.assertEqual(self.mgr.get("yandere").name, "Yuki Renamed")
        self.assertEqual(self.mgr.get("yandere").source_path, self.builtin_dir / "yandere.json")
        self.assertTrue((self.builtin_dir / "yandere.json").exists())
        with self.assertRaises(PersonalityError):
            self.mgr.delete(self.mgr.get("yandere"))
        self.assertIsNotNone(self.mgr.get("yandere"))
        # sanity: original file was in a temp copy, not the project directory
        self.assertNotEqual(self.builtin_dir.resolve(), BUILTIN_PERSONALITY_DIR.resolve())
        self.assertEqual(original_name, "Yuki")

    def test_validation_errors(self):
        bad = Personality(id="x", name=" ", archetype="Test", prompt="short", color="red")
        errors = bad.validate()
        self.assertGreaterEqual(len(errors), 3)
        with self.assertRaises(PersonalityError):
            self.mgr.save(bad)
        with self.assertRaises(PersonalityError):
            Personality.from_dict({"id": "", "name": "A", "prompt": "hello there"})

    def test_invalid_custom_file_is_skipped_and_reported(self):
        self.custom_dir.mkdir(parents=True, exist_ok=True)
        (self.custom_dir / "broken.json").write_text("{not json", encoding="utf-8")
        items = self.mgr.list()
        self.assertEqual(len([p for p in items if p.builtin]), 7)
        self.assertTrue(self.mgr.load_errors)
        self.assertIsNotNone(self.mgr.get("yandere"))

    def test_fallback_default(self):
        empty = PersonalityManager(Path(self.tmp.name) / "empty_b", Path(self.tmp.name) / "empty_c")
        fallback = empty.default()
        self.assertTrue(fallback.name)
        self.assertTrue(fallback.prompt)


if __name__ == "__main__":
    unittest.main()
