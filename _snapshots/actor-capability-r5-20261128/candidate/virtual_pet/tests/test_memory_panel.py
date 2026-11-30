import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import Pet, Store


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


class MemoryPanelHintTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.store = Store(Path(self.temp.name) / "pet.sqlite3")
        self.runner = FakeRunner()
        self.pet = Pet(self.store, model_runner=self.runner)

    def tearDown(self):
        self.temp.cleanup()

    def test_asking_to_open_panel_returns_a_hint(self):
        result = self.pet.chat("打开记忆面板")
        self.assertIn("记忆", result["reply"])
        self.assertEqual(self.runner.calls, [])

    def test_remembered_items_are_listed_for_review(self):
        self.pet.chat("钥匙在鞋柜上，帮我记住")
        result = self.pet.chat("你记住了什么")
        self.assertIn("钥匙", result["reply"])


if __name__ == "__main__":
    unittest.main()


class VoiceUndoTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.store = Store(Path(self.temp.name) / "pet.sqlite3")
        self.pet = Pet(self.store, model_runner=FakeRunner())

    def tearDown(self):
        self.temp.cleanup()

    def test_undo_removes_the_last_voice_exchange(self):
        self.pet.chat("记住：钥匙在鞋柜上")
        self.assertEqual(len(self.store.state()["messages"]), 2)
        self.assertEqual(self.store.undo_last_exchange(), 2)
        self.assertEqual(self.store.state()["messages"], [])
