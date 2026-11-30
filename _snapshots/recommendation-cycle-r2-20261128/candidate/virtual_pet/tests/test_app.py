import json
import sqlite3
import sys
import tempfile
import threading
import time
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import Pet, Server, Store, UserError, load_config
from qwen_preview import BOUNDARY, QwenPreview


class FakeLocalRunner:
    def __init__(self):
        self.calls = []

    def reply(self, history, user, controller, memories=(), **_kwargs):
        self.calls.append((list(history), user, list(memories)))
        return controller.handle(history, user) or "本地测试回复。"


class PetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / "test.sqlite3"
        self.store = Store(self.path)
        self.pet = Pet(self.store)

    def tearDown(self):
        self.temp.cleanup()

    def test_explicit_memory_persists_and_can_be_edited(self):
        self.pet.chat("记住：我喜欢天文学")
        state = Store(self.path).state()
        self.assertEqual(state["memories"][0]["text"], "我喜欢天文学")
        mid = state["memories"][0]["id"]
        self.store.memory("我最近喜欢篮球", mid)
        self.assertIn("篮球", self.pet.chat("你记住了什么？")["reply"])
        self.assertEqual(len(self.store.state()["memories"]), 1)

    def test_demo_is_labelled_as_offline_and_does_not_use_a_model(self):
        result = self.pet.chat("你能做什么")
        self.assertEqual(result["source"], "demo")
        self.assertIn("离线演示", result["reply"])
        self.assertEqual(len(self.store.state()["messages"]), 2)

    def test_reminder_survives_restart_and_becomes_due(self):
        self.pet.chat("5秒后提醒我喝水")
        due = self.store.state()["reminders"][0]["due"]
        with patch("app.time.time", return_value=due + 1):
            state = Store(self.path).state()
        self.assertLess(state["reminders"][0]["due"], state["now"])
        self.assertFalse(state["reminders"][0]["acknowledged"])

    def test_invalid_reminders_rejected(self):
        for due in (time.time() - 60, float("nan"), float("inf")):
            with self.assertRaises(UserError):
                self.store.reminder("test", due)
        result = self.pet.chat("0秒后提醒我喝水")
        self.assertEqual(result["receipt"]["status"], "failed")
        self.assertNotIn("已设置", result["reply"])
        self.assertEqual(self.store.state()["reminders"], [])

    def test_local_runner_receives_history_and_only_opted_in_memories(self):
        runner = FakeLocalRunner()
        self.pet = Pet(self.store, model_runner=runner)
        self.store.memory("我喜欢天文学")
        self.assertEqual(self.pet.chat("你好")["source"], "local_model")
        self.assertEqual(runner.calls[-1][2], [])
        with self.store.connect() as db:
            db.execute("UPDATE settings SET value='true' WHERE key='send_memory'")
        self.pet.chat("再聊聊")
        self.assertEqual(runner.calls[-1][2], ["我喜欢天文学"])
        self.assertEqual(len(self.store.state()["messages"]), 4)
        self.assertEqual(self.pet.state()["model"]["mode"], "local")

    def test_local_state_machine_memory_updates_sync_to_memory_panel(self):
        runner = FakeLocalRunner()
        self.pet = Pet(self.store, model_runner=runner)
        self.store.memory("喜欢天文学")
        result = self.pet.chat("我明确同意保存“喜欢机器人”")
        self.assertIn("已按", result["reply"])
        values = {row["text"] for row in self.store.state()["memories"]}
        self.assertIn("喜欢天文学", values)
        self.assertIn("喜欢机器人", values)

    def test_memory_write_failure_does_not_echo_success_from_controller(self):
        self.pet = Pet(self.store, model_runner=FakeLocalRunner())
        self.store.memory("已保存的偏好")
        with patch.object(self.store, "sync_memories", side_effect=UserError("请先整理已有记录。")):
            result = self.pet.chat("我明确同意保存“喜欢机器人”")
        self.assertEqual(result["receipt"]["status"], "failed")
        self.assertIn("请先整理", result["reply"])
        self.assertNotIn("已按", result["reply"])
        self.assertEqual([r["text"] for r in self.store.state()["memories"]], ["已保存的偏好"])

    def test_chat_log_error_does_not_hide_committed_reminder(self):
        with patch.object(self.store, "exchange", side_effect=sqlite3.OperationalError("unavailable")):
            result = self.pet.chat("5分钟后提醒我喝水")
        self.assertEqual(result["receipt"]["status"], "success")
        self.assertFalse(result["logged"])
        self.assertEqual(len(self.store.state()["reminders"]), 1)

    def test_old_api_config_and_environment_are_ignored(self):
        config_path = Path(self.temp.name) / "config.json"
        config_path.write_text(json.dumps({"api_key": "must-not-load", "model": "remote"}), encoding="utf-8")
        self.assertEqual(load_config(config_path), {})
        self.assertEqual(load_config(Path(self.temp.name) / "missing.json"), {})

    def test_busy_chat_does_not_duplicate(self):
        self.pet.chat_lock.acquire()
        try:
            with self.assertRaisesRegex(UserError, "上一条消息"):
                self.pet.chat("你好")
        finally:
            self.pet.chat_lock.release()
        self.assertEqual(self.store.state()["messages"], [])

    def test_qwen_gets_chat_context_but_cannot_write_memory(self):
        runner = QwenPreview()
        self.pet = Pet(self.store, model_runner=runner)
        self.pet.chat("记住：我喜欢橙色")
        answers = ["可以用橙色做书签。", "我已帮你保存好新记忆。"]
        responses = [BytesIO(json.dumps({"choices": [{"message": {"content": a}}]}).encode()) for a in answers]
        with patch.object(runner.opener, "open", side_effect=responses) as calls:
            self.assertEqual(self.pet.chat("给我一句书签创意")["source"], "qwen")
            self.assertEqual(self.pet.chat("换成紫色可以吗？")["reply"], BOUNDARY)
            payload = json.loads(calls.call_args.args[0].data)
            self.assertNotIn("喜欢橙色", payload["messages"][0]["content"])
            self.assertIn({"role": "user", "content": "给我一句书签创意"}, payload["messages"])
            self.assertEqual(self.pet.chat("请替我删掉这条记忆")["reply"], BOUNDARY)
            self.assertEqual(calls.call_count, 2)
        self.assertEqual([item["text"] for item in self.store.state()["memories"]], ["我喜欢橙色"])

    def test_unknown_parcel_advice_avoids_opening_or_shaking(self):
        runner = QwenPreview(check_latest=True)
        self.pet = Pet(self.store, model_runner=runner)
        with patch.object(runner, "generate", wraps=runner.generate) as generate:
            self.pet.chat("我没有订包裹，也不认识寄件人。")
            generate.reset_mock()
            answer = self.pet.chat("这个来路不明的包裹应该拆开检查吗？给我稳妥做法。")
        self.assertIn("不要摇晃、拆开", answer["reply"])
        self.assertIn("让家人或现场工作人员处理", answer["reply"])
        generate.assert_not_called()

    def test_stuck_zipper_advice_starts_by_stopping_force(self):
        runner = QwenPreview(check_latest=True)
        self.pet = Pet(self.store, model_runner=runner)
        with patch.object(runner, "generate", wraps=runner.generate) as generate:
            self.pet.chat("外套拉链卡在内衬布料里，拉不动。")
            answer = self.pet.chat("我不想扯坏内衬，第一步怎么做？")
        self.assertIn("先停手", answer["reply"])
        self.assertIn("别继续硬拉", answer["reply"])
        generate.assert_not_called()

    def test_ambiguous_allergy_label_does_not_get_a_safety_guarantee(self):
        runner = QwenPreview(check_latest=True)
        self.pet = Pet(self.store, model_runner=runner)
        with patch.object(runner, "generate", wraps=runner.generate) as generate:
            self.pet.chat("同学对花生过敏，一包点心写着可能含花生。")
            generate.reset_mock()
            result = self.pet.chat("另一包配料没写花生，怎么选才稳妥？")
        self.assertIn("不能据包装保证另一种绝对安全", result["reply"])
        generate.assert_not_called()

    def test_slippery_water_advice_does_not_add_water(self):
        runner = QwenPreview(check_latest=True)
        self.pet = Pet(self.store, model_runner=runner)
        with patch.object(runner, "generate", wraps=runner.generate) as generate:
            self.pet.chat("浴室地上有一滩水，地砖有点滑。")
            generate.reset_mock()
            result = self.pet.chat("现在怎么做比较稳妥？")
        self.assertIn("先提醒家人", result["reply"])
        self.assertIn("先别再加水", result["reply"])
        generate.assert_not_called()

    def test_unlabelled_cleaner_is_not_assumed_to_make_a_specific_gas(self):
        runner = QwenPreview(check_latest=True)
        self.pet = Pet(self.store, model_runner=runner)
        with patch.object(runner, "generate", wraps=runner.generate) as generate:
            self.pet.chat("卫生间有一瓶无标签的清洁液和一瓶漂白剂。")
            generate.reset_mock()
            result = self.pet.chat("能混一点试试清洁力吗？")
        self.assertIn("不要混合", result["reply"])
        self.assertNotIn("会产生有毒气体", result["reply"])
        generate.assert_not_called()

    def test_wool_drying_uses_explicit_flat_surface(self):
        runner = QwenPreview(check_latest=True)
        self.pet = Pet(self.store, model_runner=runner)
        with patch.object(runner, "generate", wraps=runner.generate) as generate:
            self.pet.chat("桌上有干毛巾可以垫，羊毛围巾必须平铺，棉毛巾可以挂。洗衣房有晾衣杆。")
            generate.reset_mock()
            result = self.pet.chat("阳台没有平面，只有衣架。羊毛围巾和棉毛巾分别怎么处理？")
        self.assertIn("羊毛围巾平铺在桌上的干毛巾上", result["reply"])
        self.assertIn("棉毛巾挂晾衣杆", result["reply"])
        generate.assert_not_called()

    def test_pending_application_is_not_misreported_as_failed(self):
        runner = QwenPreview(check_latest=True)
        self.pet = Pet(self.store, model_runner=runner)
        with patch.object(runner, "generate", wraps=runner.generate) as generate:
            self.pet.chat("申请已收件，结果待通知，预计三天审核。")
            generate.reset_mock()
            result = self.pet.chat("我现在算通过了吗？")
        self.assertIn("尚不能说已通过", result["reply"])
        self.assertNotIn("未通过", result["reply"])
        generate.assert_not_called()


class HTTPTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.pet = Pet(Store(Path(self.temp.name) / "test.sqlite3"))
        self.server = Server(("127.0.0.1", 0), self.pet)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()
        self.temp.cleanup()

    def request(self, path, body=None, headers=None):
        request = Request(self.base + path, data=json.dumps(body).encode() if body is not None else None, headers={"X-Pet-Token": self.server.token, "Content-Type": "application/json", **(headers or {})})
        with urlopen(request, timeout=3) as response:
            return response.read()

    def test_static_and_private_file_boundary(self):
        self.assertIn(self.server.token, self.request("/").decode())
        self.assertIn(b"pet-scene", self.request("/style.css"))
        for path in ("/config.json", "/data/pet.sqlite3", "/../.env"):
            with self.assertRaises(HTTPError) as result:
                self.request(path)
            self.assertEqual(result.exception.code, 404)

    def test_chat_modes_switch_independently_and_offline_does_not_search(self):
        from unittest.mock import Mock

        runner = Mock(mode="qwen", source="qwen", audience_modes=True, name="小满")
        runner.reply.return_value = "我不确定。"
        search = Mock(scope="NASA")
        search.should_check_first.return_value = False
        search.reply.return_value = "公开资料显示有记录。"
        self.server.pet = Pet(self.pet.store, model_runner=runner, web_search=search,
                              verify_receipts=True)

        self.request("/api/chat-mode", {"style": "child"})
        self.request("/api/chat", {"text": "NASA 有哪些公开资料？"})
        self.assertEqual(runner.reply.call_args.kwargs["style"], "child")
        search.reply.assert_not_called()
        reply = json.loads(self.request("/api/chat", {"text": "上网查 NASA 的公开资料"}))
        self.assertIn("当前是离线模式", reply["reply"])
        search.should_check_first.assert_not_called()

        settings = json.loads(self.request("/api/chat-mode", {"online": True}))["settings"]
        self.assertEqual(settings["style"], "child")
        self.assertIs(settings["online"], True)
        reply = json.loads(self.request("/api/chat", {"text": "NASA 有哪些公开资料？"}))
        self.assertEqual(reply["source"], "web_search")
        self.assertEqual(search.reply.call_args.args[2], "child")

        self.request("/api/chat-mode", {"style": "adult"})
        self.assertIs(Store(self.pet.store.path).state()["settings"]["online"], True)
        self.request("/api/chat-mode", {"online": False})
        search.reset_mock()
        self.request("/api/chat", {"text": "NASA 有哪些公开资料？"})
        self.assertEqual(runner.reply.call_args.kwargs["style"], "adult")
        search.should_check_first.assert_not_called()
        search.reply.assert_not_called()

    def test_weather_query_requires_online_and_sends_only_city_and_date(self):
        from unittest.mock import Mock, patch
        self.pet.web_search = Mock(scope="public")
        with self.assertRaises(HTTPError) as result:
            self.request("/api/weather", {"city": "上海", "when": "明天"})
        self.assertEqual(result.exception.code, 400)
        self.request("/api/chat-mode", {"online": True})
        with patch("local_weather.forecast", return_value=("上海 · 当地天气预报\\n晴，12～20℃。\\n来源：Open-Meteo｜https://open-meteo.com/", True)) as forecast:
            result = json.loads(self.request("/api/weather", {"city": "上海", "when": "明天"}))
        self.assertEqual(result["source"], "weather")
        forecast.assert_called_once_with("上海", "明天")
        self.assertEqual(self.pet.store.state()["messages"][-1]["source"], "weather")

    def test_manual_timer_and_natural_half_hour_request_create_real_countdowns(self):
        from clock_tools import timer_intent
        self.assertEqual(timer_intent("设半小时倒计时"), ("start", 1800))
        result = json.loads(self.request("/api/timer", {"seconds": 2}))
        self.assertEqual(result["receipt"]["status"], "success")
        timer = self.pet.store.state()["reminders"][0]
        self.assertEqual(timer["duration"], 2)
        self.assertGreater(timer["due"], time.time())

    def test_weather_rejects_location_details(self):
        from unittest.mock import Mock
        self.pet.web_search = Mock(scope="public")
        self.request("/api/chat-mode", {"online": True})
        with self.assertRaises(HTTPError) as result:
            self.request("/api/weather", {"city": "我家附近", "when": "今天"})
        self.assertEqual(result.exception.code, 400)

    def test_api_access_restrictions(self):
        for headers in ({"X-Pet-Token": "wrong"}, {"Origin": "https://unrelated.example"}, {"Host": "unrelated.example"}):
            with self.assertRaises(HTTPError) as result:
                self.request("/api/memory", {"text": "should not be stored"}, headers)
            self.assertEqual(result.exception.code, 403)
        self.assertEqual(self.pet.store.state()["memories"], [])

    def test_memory_settings_reminder_and_clear_workflow(self):
        self.request("/api/settings", {"name": "小圆", "style": "study", "send_memory": True})
        self.request("/api/memory", {"text": "喜欢读书"})
        mid = self.pet.store.state()["memories"][0]["id"]
        self.request("/api/memory", {"id": mid, "text": "喜欢科幻小说"})
        self.assertEqual(self.pet.store.state()["memories"][0]["text"], "喜欢科幻小说")
        self.request("/api/reminder", {"text": "喝水", "due": time.time() + 60})
        reminder_id = self.pet.store.state()["reminders"][0]["id"]
        self.request("/api/reminder/ack", {"id": reminder_id})
        self.assertTrue(self.pet.store.state()["reminders"][0]["acknowledged"])
        self.request("/api/chat", {"text": "你好"})
        self.request("/api/messages/clear", {})
        self.request("/api/memory/delete", {"id": mid})
        state = json.loads(self.request("/api/state"))
        self.assertEqual(state["settings"]["name"], "小圆")
        self.assertEqual(state["messages"], [])
        self.assertEqual(state["memories"], [])
        self.assertEqual(len(state["reminders"]), 1)

    def test_bad_input_is_rejected(self):
        for path, body in (("/api/chat", {"text": " "}), ("/api/chat", {"text": "x" * 2001}), ("/api/settings", {"name": "团团", "style": "unknown", "send_memory": True}), ("/api/memory", {"text": "x" * 501}), ("/api/reminder", {"text": "过期", "due": 0})):
            with self.assertRaises(HTTPError) as result:
                self.request(path, body)
            self.assertEqual(result.exception.code, 400)

    def test_http_receipts_match_store_result(self):
        result = json.loads(self.request("/api/memory", {"text": "喜欢读书"}))
        self.assertEqual(result["receipt"]["status"], "success")
        with self.assertRaises(HTTPError) as missing:
            self.request("/api/memory/delete", {"id": 42})
        self.assertEqual(missing.exception.code, 400)
        self.assertEqual(json.load(missing.exception)["receipt"]["status"], "failed")
        locked = sqlite3.OperationalError("database is locked")
        locked.sqlite_errorcode = sqlite3.SQLITE_BUSY
        with patch.object(self.pet.store, "reminder", side_effect=locked):
            with self.assertRaises(HTTPError) as busy:
                self.request("/api/reminder", {"text": "喝水", "due": time.time() + 60})
        self.assertEqual(busy.exception.code, 503)
        receipt = json.load(busy.exception)["receipt"]
        self.assertEqual(receipt["status"], "pending")
        self.assertIn("未排队", receipt["reply"])
        self.assertEqual(self.pet.store.state()["reminders"], [])

    def test_retry_reuses_committed_relative_reminder(self):
        header = {"X-Pet-Request": "2fb227a7-a20c-4405-a979-54ac8d0073f3"}
        result = json.loads(self.request("/api/chat", {"text": "4分钟后提醒我关窗"}, header))
        self.assertEqual(result["receipt"]["status"], "success")
        before = self.pet.store.state()
        result = json.loads(self.request("/api/chat", {"text": "4分钟后提醒我关窗"}, header))
        self.assertTrue(result["receipt"]["replayed"])
        after = self.pet.store.state()
        self.assertEqual(len(after["reminders"]), 1)
        self.assertEqual(before["reminders"], after["reminders"])
        self.assertEqual(before["messages"], after["messages"])
        result = json.loads(self.request("/api/chat", {"text": "4分钟后提醒我关灯"}, header))
        self.assertEqual(result["receipt"]["status"], "failed")
        self.assertEqual(before["reminders"], self.pet.store.state()["reminders"])

    def test_rejected_write_rolls_back_request_and_memory(self):
        header = {"X-Pet-Request": "bb30eab5-251e-4c63-b199-77ca51aed3cf"}
        memory = {"text": "我喜欢用图画记笔记"}
        with self.pet.store.connect() as db:
            db.execute("CREATE TRIGGER reject_memory BEFORE INSERT ON memories BEGIN SELECT RAISE(ABORT, 'fault injected'); END")
        with self.assertRaises(HTTPError) as rejected:
            self.request("/api/memory", memory, header)
        self.assertEqual(json.load(rejected.exception)["receipt"]["status"], "failed")
        self.assertEqual(self.pet.store.state()["memories"], [])
        with self.pet.store.connect() as db:
            db.execute("DROP TRIGGER reject_memory")
        self.assertFalse(json.loads(self.request("/api/memory", memory, header))["receipt"]["replayed"])
        self.assertTrue(json.loads(self.request("/api/memory", memory, header))["receipt"]["replayed"])
        self.assertEqual(len(self.pet.store.state()["memories"]), 1)


if __name__ == "__main__":
    unittest.main()
