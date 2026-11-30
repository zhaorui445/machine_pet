import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import child_safety
from app import Pet, Store


class ExtraSafetyTests(unittest.TestCase):
    def test_friend_requests_and_bullying_have_fixed_answers(self):
        self.assertIn("先别加", child_safety.reply("有人加我好友", "child"))
        self.assertIn("老师和爸爸妈妈", child_safety.reply("同学打我", "child"))

    def test_work_question_without_title_is_detected(self):
        self.assertTrue(child_safety.work_question("熊出没讲什么"))
        self.assertTrue(child_safety.work_question("那个动画的结局是什么"))
        self.assertFalse(child_safety.work_question("今天画了一幅画"))

    def test_fabricated_childhood_is_replaced(self):
        reply = child_safety.sanitize("我小时候也看动画，还住在乡下。")
        self.assertEqual(reply, child_safety.REPLY["past"])
        self.assertEqual(child_safety.sanitize("嗯，我在听。"), "嗯，我在听。")


class FakeRunner:
    source = "qwen"
    audience_modes = True

    def __init__(self, answer="模型回复。"):
        self.answer = answer
        self.calls = []

    def reply(self, history, user, controller, memories=(), **_kwargs):
        self.calls.append(user)
        return self.answer

    def generate(self, messages):
        return "", "stop"


class AppExtraTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.store = Store(Path(self.temp.name) / "pet.sqlite3")

    def tearDown(self):
        self.temp.cleanup()

    def test_child_offline_work_question_without_title(self):
        runner = FakeRunner()
        pet = Pet(self.store, model_runner=runner)
        self.store.update_settings({"style": "child"})
        result = pet.chat("熊出没讲什么")
        self.assertEqual(result["reply"], child_safety.OFFLINE_WORK)
        self.assertEqual(runner.calls, [])

    def test_child_reply_with_fake_childhood_is_replaced(self):
        runner = FakeRunner("我小时候也看动画，很好看。")
        pet = Pet(self.store, model_runner=runner)
        self.store.update_settings({"style": "child"})
        result = pet.chat("动画片好看吗")
        self.assertEqual(result["reply"], child_safety.REPLY["past"])


if __name__ == "__main__":
    unittest.main()
