import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import text_library
from app import Pet, Store


class LookupTests(unittest.TestCase):
    def test_date_question_is_dynamic(self):
        reply = text_library.lookup("今天几号", "adult")
        self.assertIn("星期", reply)

    def test_common_fact_answers(self):
        self.assertIn("24", text_library.lookup("一天有多少小时", "adult"))
        self.assertIn("365", text_library.lookup("一年多少天", "child"))

    def test_child_wording_differs(self):
        adult = text_library.lookup("水多少度开", "adult")
        child = text_library.lookup("水多少度开", "child")
        self.assertNotEqual(adult, child)
        self.assertIn("100", child)

    def test_child_only_entry_is_not_served_to_adults(self):
        self.assertIsNone(text_library.lookup("为什么要刷牙", "adult"))
        self.assertIn("刷牙", text_library.lookup("为什么要刷牙", "child"))

    def test_unrelated_question_is_not_intercepted(self):
        self.assertIsNone(text_library.lookup("帮我写首诗", "adult"))
        self.assertIsNone(text_library.lookup("", "child"))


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


class AppLibraryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.store = Store(Path(self.temp.name) / "pet.sqlite3")

    def tearDown(self):
        self.temp.cleanup()

    def test_library_skips_the_model(self):
        runner = FakeRunner()
        pet = Pet(self.store, model_runner=runner)
        self.store.update_settings({"style": "adult"})
        result = pet.chat("一天有多少小时")
        self.assertEqual(runner.calls, [])
        self.assertIn("24", result["reply"])
        self.assertEqual(result["source"], "local")

    def test_child_uses_child_wording(self):
        runner = FakeRunner()
        pet = Pet(self.store, model_runner=runner)
        self.store.update_settings({"style": "child"})
        result = pet.chat("为什么要刷牙")
        self.assertEqual(runner.calls, [])
        self.assertIn("刷", result["reply"])


if __name__ == "__main__":
    unittest.main()


class BatchTwoTests(unittest.TestCase):
    def test_health_entry_has_both_wordings(self):
        self.assertIn("医院", text_library.lookup("感冒怎么办", "adult"))
        self.assertIn("爸爸妈妈", text_library.lookup("感冒怎么办", "child"))

    def test_safety_entries(self):
        self.assertIn("关机", text_library.lookup("手机掉水里", "adult"))
        self.assertIn("大人", text_library.lookup("手机掉水里", "child"))
        self.assertIn("楼梯", text_library.lookup("着火怎么办", "adult"))

    def test_science_entries(self):
        self.assertIn("反射", text_library.lookup("为什么有回声", "adult"))
        self.assertIn("弹回来", text_library.lookup("为什么有回声", "child"))

    def test_adult_only_entries_do_not_leak_to_children(self):
        self.assertIn("数据", text_library.lookup("怎么提加薪", "adult"))
        child = text_library.lookup("怎么提加薪", "child")
        self.assertTrue(child is None or "大人" in child)

    def test_batch_size(self):
        self.assertGreaterEqual(len(text_library.ENTRIES), 90)


class BatchThreeTests(unittest.TestCase):
    def test_pet_entries(self):
        self.assertIn("疫苗", text_library.lookup("被猫抓伤", "adult"))
        self.assertIn("大人", text_library.lookup("被猫抓伤", "child"))
        self.assertIn("不能", text_library.lookup("狗能吃巧克力吗", "child"))

    def test_travel_entries(self):
        self.assertIn("100", text_library.lookup("坐飞机能带什么", "adult"))
        self.assertIn("大人", text_library.lookup("晕车怎么办", "child"))

    def test_money_entries(self):
        self.assertIn("50%", text_library.lookup("预算怎么定", "adult"))
        self.assertIn("50", text_library.lookup("存款保险", "adult"))

    def test_local_life_entries(self):
        self.assertIn("平台", text_library.lookup("快递丢了", "adult"))
        self.assertIn("大人", text_library.lookup("快递丢了", "child"))

    def test_library_size(self):
        self.assertGreaterEqual(len(text_library.ENTRIES), 125)
