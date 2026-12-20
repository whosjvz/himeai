import unittest

from himeai.core.extractor import (
    extract_heuristics,
    normalize_memory_sentence,
    normalize_smart_candidates,
)


def contents(text):
    return [c.content for c in extract_heuristics(text)]


def by_key(text, key):
    return [c for c in extract_heuristics(text) if c.key == key]


class HeuristicExtractorTests(unittest.TestCase):
    def test_name_and_nickname(self):
        self.assertIn("The user's name is Alex.", contents("Hey, my name is Alex and I like coffee."))
        self.assertEqual(by_key("Hey, my name is Alex.", "name")[0].importance, 5)
        self.assertIn("The user's name is Maya.", contents("I'm Maya. Nice to meet you!"))
        self.assertIn("The user's name is Sam.", contents("I'm Sam."))
        self.assertIn("The user likes to be called Lex.", contents("Call me Lex, please."))
        self.assertEqual(by_key("Call me Lex.", "nickname")[0].importance, 4)
        self.assertIn("The user likes to be called Bean.", contents("you can call me Bean"))

    def test_name_false_positives(self):
        for text in ["I'm tired.", "I'm going to bed.", "I'm a bit sleepy.", "call me later", "I'm sorry.", "I'm Monday"]:
            self.assertFalse(by_key(text, "name"), text)
            self.assertFalse(by_key(text, "nickname"), text)

    def test_likes_and_dislikes(self):
        names = contents("I really love playing guitar and I hate loud parties.")
        self.assertIn("The user likes playing guitar.", names)
        self.assertIn("The user dislikes loud parties.", names)
        c = contents("I don't like cilantro but I love sushi.")
        self.assertIn("The user dislikes cilantro.", c)
        self.assertIn("The user likes sushi.", c)
        self.assertIn("The user likes oat milk lattes.", contents("I'm into oat milk lattes lately."))
        self.assertIn("The user prefers tea over coffee.", contents("I prefer tea over coffee."))
        self.assertIn("The user dislikes mint.", contents("I can't stand mint."))

    def test_likes_do_not_store_you(self):
        for text in ["I love you", "I love you so much", "I like u", "I like you too", "I love it", "I love this", "I like that"]:
            interests = [c for c in extract_heuristics(text) if c.category == "interest"]
            self.assertEqual(interests, [], text)
        love = [c for c in extract_heuristics("I really love you") if c.category == "relationship"]
        self.assertTrue(love)

    def test_preference_when_you(self):
        c = contents("I like it when you call me baby.")
        self.assertIn("The user likes it when you call me baby.", c)
        c2 = contents("I hate when you ignore me.")
        self.assertIn("The user dislikes it when you ignore me.", c2)
        c3 = contents("Please don't call me buddy.")
        self.assertIn("The user does not want to be called buddy.", c3)

    def test_favorites_and_birthday(self):
        fav = by_key("My favorite drink is oat milk lattes.", "favorite_drink")
        self.assertEqual(fav[0].content, "The user's favorite drink is oat milk lattes.")
        self.assertEqual(fav[0].category, "preference")
        bday = by_key("My birthday is March 3rd!", "birthday")
        self.assertEqual(bday[0].content, "The user's birthday is March 3rd.")
        self.assertEqual(bday[0].importance, 4)
        self.assertEqual(by_key("My birthday was so fun yesterday.", "birthday"), [])
        ann = by_key("Our anniversary is June 12.", "anniversary")
        self.assertIn("June 12", ann[0].content)
        self.assertEqual(ann[0].category, "relationship")

    def test_hobbies_and_facts(self):
        h = contents("I play guitar. I code in my free time.")
        self.assertIn("The user enjoys playing guitar.", h)
        self.assertIn("The user enjoys coding.", h)
        facts = contents("I live in Seattle and I work as a nurse.")
        self.assertIn("The user lives in Seattle.", facts)
        self.assertIn("The user works as a nurse.", facts)
        self.assertIn("The user is a software engineer.", contents("I'm a software engineer."))
        self.assertIn("The user studies computer science.", contents("I study computer science."))
        self.assertIn("The user is from Canada.", contents("I'm from Canada."))
        self.assertFalse(contents("I'm a bit tired."))
        self.assertFalse(contents("I'm going to be late."))

    def test_pets_relationships_events(self):
        self.assertIn("The user has a cat named Luna.", contents("I have a cat named Luna."))
        self.assertIn("The user's dog is named Max.", contents("My dog's name is Max."))
        self.assertIn("The user has a dog.", contents("I have a dog."))
        self.assertIn("The user's sister is named Mia.", contents("My sister is named Mia."))
        self.assertIn("The user has a brother.", contents("I have a brother."))
        self.assertIn("The user calls you their girlfriend.", contents("You are my girlfriend, okay?"))
        self.assertIn("The user got a new job at Google.", contents("I got a new job at Google!"))
        self.assertIn("The user is moving to Berlin next month.", contents("I'm moving to Berlin next month."))

    def test_small_talk_produces_nothing(self):
        for text in ["hi", "lol nice", "how are you?", "what are you doing?", "I'm so bored", "that sounds cool", ""]:
            self.assertEqual(extract_heuristics(text), [], text)

    def test_dedupes_within_message(self):
        cands = extract_heuristics("I like coffee. I really like coffee!")
        likes = [c for c in cands if c.content == "The user likes coffee."]
        self.assertEqual(len(likes), 1)


class SmartExtractorTests(unittest.TestCase):
    def test_normalize_memory_sentence(self):
        self.assertEqual(normalize_memory_sentence("I play guitar"), "The user plays guitar.")
        self.assertEqual(normalize_memory_sentence("I'm a nurse."), "The user is a nurse.")
        self.assertEqual(normalize_memory_sentence("They like sushi"), "The user likes sushi.")
        self.assertEqual(normalize_memory_sentence("My favorite color is black"), "The user's favorite color is black.")
        self.assertEqual(normalize_memory_sentence("likes coffee"), "The user likes coffee.")
        self.assertEqual(normalize_memory_sentence("Name is Alex"), "The user's name is Alex.")
        self.assertIsNone(normalize_memory_sentence("Is he okay?"))
        self.assertIsNone(normalize_memory_sentence("banana"))
        self.assertIsNone(normalize_memory_sentence(""))
        self.assertEqual(normalize_memory_sentence("user lives in Paris"), "The user lives in Paris.")

    def test_validate_smart_items(self):
        raw = {
            "memories": [
                {"category": "hobby", "key": "Guitar!", "content": "I play guitar every day", "importance": 9},
                {"category": "interest", "key": "", "content": "They like sushi", "importance": 3},
                {"category": "invalid", "content": "The user has a dog.", "importance": "x"},
                {"category": "fact", "content": "What is this?", "importance": 3},
                {"category": "fact", "content": "The user is a wizard.", "importance": 2},
                "not a dict",
                {"category": "hobby", "content": "I play guitar every day", "importance": 4},
            ]
        }
        items = normalize_smart_candidates(raw)
        self.assertEqual([c.content for c in items], [
            "The user plays guitar every day.",
            "The user likes sushi.",
            "The user has a dog.",
            "The user is a wizard.",
        ])
        self.assertEqual(items[0].category, "hobby")
        self.assertEqual(items[0].key, "guitar")
        self.assertEqual(items[0].importance, 5)
        self.assertEqual(items[0].source, "smart")
        self.assertEqual(items[2].category, "fact")
        self.assertEqual(items[2].importance, 3)

    def test_validate_non_list(self):
        self.assertEqual(normalize_smart_candidates(None), [])
        self.assertEqual(normalize_smart_candidates("nope"), [])
        self.assertEqual(normalize_smart_candidates({"memories": "nope"}), [])
        self.assertEqual(normalize_smart_candidates({"memories": []}), [])
        self.assertEqual(normalize_smart_candidates([{"content": "I like tea"}])[0].content, "The user likes tea.")


if __name__ == "__main__":
    unittest.main()
