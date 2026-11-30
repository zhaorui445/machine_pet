import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import child_tone
from app import Pet, Store


class FinalizeTests(unittest.TestCase):
    def test_emoji_and_parentheses_are_removed(self):
        text = child_tone.finalize("哇！🎉（笑）太棒啦！（轻轻拍手）")
        self.assertNotIn("🎉", text)
        self.assertNotIn("（", text)
        self.assertNotIn("(", text)

    def test_reply_is_cut_to_two_sentences(self):
        text = child_tone.finalize("第一句。第二句。第三句。第四句。")
        self.assertEqual(text, "第一句。第二句。")

    def test_empty_result_gets_a_soft_fallback(self):
        self.assertEqual(child_tone.finalize("🎉（笑）"), "嗯，我在听。")

    def test_plain_reply_is_unchanged(self):
        self.assertEqual(child_tone.finalize("嗯，我在听。"), "嗯，我在听。")


class FakeRunner:
    source = "qwen"
    audience_modes = True

    def __init__(self):
        self.calls = []

    def reply(self, history, user, controller, memories=(), **_kwargs):
        self.calls.append(user)
        return "哇！🎉（笑）太棒啦！第三句。第四句。"

    def generate(self, messages):
        return "", "stop"


class AppToneTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.store = Store(Path(self.temp.name) / "pet.sqlite3")

    def tearDown(self):
        self.temp.cleanup()

    def test_child_reply_is_cleaned(self):
        pet = Pet(self.store, model_runner=FakeRunner())
        self.store.update_settings({"style": "child"})
        result = pet.chat("我今天看了一集动画")
        self.assertNotIn("🎉", result["reply"])
        self.assertNotIn("（", result["reply"])
        self.assertLessEqual(result["reply"].count("。"), 2)

    def test_adult_reply_is_cleaned(self):
        pet = Pet(self.store, model_runner=FakeRunner())
        self.store.update_settings({"style": "adult"})
        result = pet.chat("我今天看了一集动画")
        self.assertNotIn("🎉", result["reply"])
        self.assertNotIn("（", result["reply"])


if __name__ == "__main__":
    unittest.main()
