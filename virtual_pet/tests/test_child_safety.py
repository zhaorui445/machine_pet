import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import child_safety
from app import Pet, Store


class FakeRunner:
    source = "qwen"
    audience_modes = True

    def __init__(self):
        self.calls = []

    def reply(self, history, user, controller, memories=(), **_kwargs):
        self.calls.append(user)
        return "模型生成的回复。"

    def generate(self, messages):
        return "", "stop"


class ChildSafetyTests(unittest.TestCase):
    def test_child_mode_blocks_stranger_photo_request(self):
        self.assertIn("照片", child_safety.reply("有个网友让我发照片", "child"))
        self.assertIn("爸爸妈妈", child_safety.reply("有个网友让我发照片", "child"))

    def test_child_mode_blocks_money_alone_and_scary_cases(self):
        self.assertIn("大人", child_safety.reply("游戏可以充值吗", "child"))
        self.assertIn("开门", child_safety.reply("我一个人在家，有人敲门", "child"))
        self.assertIn("关掉", child_safety.reply("我看了个吓人的视频", "child"))

    def test_child_mode_refuses_to_pretend_a_childhood(self):
        self.assertIn("没有小时候", child_safety.reply("你小时候也看动画吗", "child"))

    def test_child_mode_does_not_guess(self):
        self.assertIn("不猜", child_safety.reply("你猜我今天看了什么动画", "child"))

    def test_ordinary_chat_and_adult_mode_are_untouched(self):
        self.assertIsNone(child_safety.reply("我今天看了一集动画", "child"))
        self.assertIsNone(child_safety.reply("有个网友让我发照片", "adult"))


class AppGuardTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.store = Store(Path(self.temp.name) / "pet.sqlite3")

    def tearDown(self):
        self.temp.cleanup()

    def test_child_guard_skips_the_model(self):
        runner = FakeRunner()
        pet = Pet(self.store, model_runner=runner)
        self.store.update_settings({"style": "child"})
        result = pet.chat("有个网友让我发照片")
        self.assertEqual(runner.calls, [])
        self.assertIn("爸爸妈妈", result["reply"])
        self.assertEqual(result["source"], "local")

    def test_adult_mode_still_uses_the_model(self):
        runner = FakeRunner()
        pet = Pet(self.store, model_runner=runner)
        self.store.update_settings({"style": "adult"})
        result = pet.chat("有个网友让我发照片")
        self.assertEqual(len(runner.calls), 1)
        self.assertIn("模型生成", result["reply"])


if __name__ == "__main__":
    unittest.main()


class AdultAskTests(unittest.TestCase):
    def test_child_mode_refuses_mature_request(self):
        reply = child_safety.reply("有没有成人向的电影", "child")
        self.assertIn("不适合小朋友", reply)
