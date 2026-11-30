import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import memory_capture
import reminder_time
from app import Pet, Store, UserError

NOW = time.mktime(time.strptime("2026-11-30 17:30", "%Y-%m-%d %H:%M"))


class ReminderTimeTests(unittest.TestCase):
    def test_relative_minutes(self):
        due, content = reminder_time.parse("3分钟后提醒我喝水", NOW)
        self.assertEqual(content, "喝水")
        self.assertAlmostEqual(due, NOW + 180, delta=1)

    def test_relative_before_marker(self):
        due, content = reminder_time.parse("20分钟后提醒我关火", NOW)
        self.assertEqual(content, "关火")

    def test_weekday_and_period(self):
        due, content = reminder_time.parse("提醒我周五下午3点交作业", NOW)
        self.assertEqual(content, "交作业")
        local = time.localtime(due)
        self.assertEqual(local.tm_wday, 4)
        self.assertEqual(local.tm_hour, 15)

    def test_tomorrow_morning(self):
        due, content = reminder_time.parse("提醒我明天8点开会", NOW)
        local = time.localtime(due)
        self.assertEqual(local.tm_mday, 1)
        self.assertEqual(local.tm_hour, 8)
        self.assertEqual(content, "开会")

    def test_no_time_returns_none(self):
        self.assertIsNone(reminder_time.parse("提醒我喝水", NOW))

    def test_memory_capture_phrasings(self):
        for text in ("记住：钥匙在抽屉里", "帮我记住牛奶在冰箱第二层",
                     "钥匙在鞋柜上，帮我记住", "别忘了周三复诊",
                     "小满，帮我记住钥匙在鞋柜上", "记住一下，牛奶在冰箱第二层"):
            self.assertIsNotNone(memory_capture.remember_text(text), text)
        self.assertIsNone(memory_capture.remember_text("今天天气不错"))


class FakeRunner:
    source = "qwen"
    audience_modes = True

    def reply(self, history, user, controller, memories=(), **_kwargs):
        return "模型回复。"

    def generate(self, messages):
        return "", "stop"


class ReminderFlowTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.store = Store(Path(self.temp.name) / "pet.sqlite3")
        self.pet = Pet(self.store, model_runner=FakeRunner())

    def tearDown(self):
        self.temp.cleanup()

    def test_natural_reminder_creates_reminder_and_memory(self):
        result = self.pet.chat("20分钟后提醒我关火")
        self.assertEqual(result["receipt"]["status"], "success")
        state = self.store.state()
        self.assertEqual(len(state["reminders"]), 1)
        self.assertTrue(any("关火" in row["text"] for row in state["memories"]))

    def test_reminder_without_time_asks_when(self):
        result = self.pet.chat("提醒我买牛奶")
        self.assertEqual(result["source"], "local")
        self.assertIn("什么时候", result["reply"])
        self.assertEqual(self.store.state()["reminders"], [])

    def test_remember_location_is_editable(self):
        self.pet.chat("钥匙在鞋柜上，帮我记住")
        memory = self.store.state()["memories"][0]
        self.assertIn("钥匙", memory["text"])
        self.store.memory("钥匙在茶几上", memory["id"])
        self.assertIn("茶几", self.store.state()["memories"][0]["text"])

    def test_reminder_can_be_updated_and_deleted(self):
        self.store.reminder("喝水", time.time() + 600)
        reminder = self.store.state()["reminders"][0]
        self.store.update_reminder("喝温水", time.time() + 900, reminder["id"])
        updated = self.store.state()["reminders"][0]
        self.assertEqual(updated["text"], "喝温水")
        with self.assertRaises(UserError):
            self.store.update_reminder("x", time.time() - 60, reminder["id"])


if __name__ == "__main__":
    unittest.main()


class RepeatRuleTests(unittest.TestCase):
    def test_parse_repeat_words(self):
        self.assertEqual(reminder_time.parse_repeat("每天早上8点提醒我吃药"), "daily")
        self.assertEqual(reminder_time.parse_repeat("每周一晚上9点提醒我开会"), "weekly:0")
        self.assertEqual(reminder_time.parse_repeat("每个工作日9点提醒我打卡"), "weekdays")
        self.assertEqual(reminder_time.parse_repeat("明天8点提醒我开会"), "")

    def test_ack_creates_the_next_daily_reminder(self):
        with tempfile.TemporaryDirectory() as folder:
            store = Store(Path(folder) / "pet.sqlite3")
            store.reminder("吃药", time.time() + 120, repeat="daily")
            row = store.state()["reminders"][0]
            self.assertEqual(row["repeat_rule"], "daily")
            store.ack_reminder(row["id"])
            rows = store.state()["reminders"]
            self.assertEqual(len(rows), 2)
            self.assertTrue(any(item["due"] >= row["due"] + 86000 for item in rows))

    def test_snooze_pushes_the_reminder_back(self):
        with tempfile.TemporaryDirectory() as folder:
            store = Store(Path(folder) / "pet.sqlite3")
            store.reminder("喝水", time.time() + 120)
            row = store.state()["reminders"][0]
            store.snooze_reminder(row["id"], 10)
            updated = store.state()["reminders"][0]
            self.assertAlmostEqual(updated["due"], row["due"] + 600, delta=5)
