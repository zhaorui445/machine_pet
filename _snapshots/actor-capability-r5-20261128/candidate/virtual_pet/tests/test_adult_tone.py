import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import adult_tone
from app import Pet, Store


class FinalizeTests(unittest.TestCase):
    def test_emoji_parentheses_and_wave_dash_are_removed(self):
        text = adult_tone.finalize("结论是这样。🎉（笑）可以试试～")
        self.assertNotIn("🎉", text)
        self.assertNotIn("（", text)
        self.assertNotIn("～", text)

    def test_reply_is_cut_to_three_sentences(self):
        text = adult_tone.finalize("第一句。第二句。第三句。第四句。第五句。")
        self.assertEqual(text, "第一句。第二句。第三句。")

    def test_invented_self_history_is_dropped(self):
        text = adult_tone.finalize("我小时候也这样。你可以先试一周。")
        self.assertNotIn("我小时候", text)
        self.assertIn("一周", text)

    def test_empty_result_gets_a_soft_fallback(self):
        self.assertEqual(adult_tone.finalize("🎉"), "我在。")


class FakeRunner:
    source = "qwen"
    audience_modes = True

    def __init__(self):
        self.calls = []

    def reply(self, history, user, controller, memories=(), **_kwargs):
        self.calls.append(user)
        return "先给结论。🎉（笑）第二句。第三句。第四句。"

    def generate(self, messages):
        return "", "stop"


class AppAdultTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.store = Store(Path(self.temp.name) / "pet.sqlite3")

    def tearDown(self):
        self.temp.cleanup()

    def test_adult_reply_is_cleaned(self):
        pet = Pet(self.store, model_runner=FakeRunner())
        self.store.update_settings({"style": "adult"})
        result = pet.chat("我最近在考虑跳槽，你怎么看")
        self.assertNotIn("🎉", result["reply"])
        self.assertNotIn("（", result["reply"])
        self.assertLessEqual(result["reply"].count("。"), 3)


if __name__ == "__main__":
    unittest.main()
