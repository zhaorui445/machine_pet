import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import child_safety
from app import Pet, Store
from public_search import Hit, PublicSearch


class ContentFilterTests(unittest.TestCase):
    def test_adult_topics_are_flagged(self):
        self.assertTrue(child_safety.content_unsafe("片中角色最后自杀了"))
        self.assertTrue(child_safety.content_unsafe("血腥的场面"))

    def test_ordinary_cartoon_text_is_allowed(self):
        self.assertFalse(child_safety.content_unsafe("熊大和熊二保护森林，和小偷斗智斗勇"))


class ChildSearchTests(unittest.TestCase):
    def test_adult_excerpt_is_not_shown_to_a_child(self):
        class Unsafe(PublicSearch):
            chinese_first = False
            def wiki(self, name):
                yield Hit("某作品", "故事里有人自杀，场面血腥。", "https://example.org/x")

        called = []

        def generate(messages):
            called.append(messages)
            return '{"answer":"不该出现","sources":[1]}', "stop"

        answer = Unsafe().reply("《某作品》讲了什么？", "", "child", generate)
        self.assertEqual(answer, child_safety.SAFE_WORK)
        self.assertEqual(called, [])

    def test_safe_excerpt_still_answers_with_sources(self):
        class Safe(PublicSearch):
            chinese_first = False
            def wiki(self, name):
                yield Hit("熊出没", "熊大和熊二保护森林，和小偷斗智斗勇。", "https://example.org/b")

        def generate(messages):
            return '{"answer":"熊大熊二保护森林。","sources":[1]}', "stop"

        answer = Safe().reply("《熊出没》讲了什么？", "", "child", generate)
        self.assertIn("保护森林", answer)
        self.assertIn("来源：熊出没", answer)


class FakeRunner:
    source = "qwen"
    audience_modes = True

    def __init__(self):
        self.calls = []

    def reply(self, history, user, controller, memories=(), **_kwargs):
        self.calls.append(user)
        return "模型回复。"

    def generate(self, messages):
        return "", "stop"


class OfflineWorkTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.store = Store(Path(self.temp.name) / "pet.sqlite3")

    def tearDown(self):
        self.temp.cleanup()

    def test_child_offline_knowledge_question_is_deterministic(self):
        runner = FakeRunner()
        pet = Pet(self.store, model_runner=runner)
        self.store.update_settings({"style": "child"})
        result = pet.chat("《熊出没》讲了什么？")
        self.assertEqual(result["reply"], child_safety.OFFLINE_WORK)
        self.assertEqual(runner.calls, [])
        self.assertEqual(result["source"], "local")


if __name__ == "__main__":
    unittest.main()
