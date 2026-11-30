"""Independent virtual pet. Python 3.11+, standard library only."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import secrets
import sqlite3
import sys
import threading
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from clock_tools import clock_reply, duration_label, timer_intent
import local_weather
import memory_capture
import reminder_time
import offline_voice
from recommendation_guard import independent_share
from request_contract import RequestContract
from operation_intent import offline_offer
from companion import Companion
from reply_timing import trace_chat, trace_action

ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
STYLES = {"gentle", "brief", "study"}
AUDIENCE_STYLES = {"child", "adult"}


class UserError(Exception):
    pass


@dataclass(frozen=True)
class Receipt:
    operation: str
    status: str
    reply: str
    replayed: bool = False


def operation_receipt(operation, label, action, success):
    try:
        applied = action()
    except UserError as exc:
        return Receipt(operation, "failed", f"{label}失败：{exc}")
    except sqlite3.Error as exc:
        code = getattr(exc, "sqlite_errorcode", 0)
        if code & 0xff in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
            return Receipt(operation, "pending", f"本机存储正在处理其他请求。本次{label}未确认，也未排队；请稍后先查看面板，再决定是否重试。")
        return Receipt(operation, "failed", f"无法确认{label}是否完成。请先查看面板，检查本机存储后再决定是否重试。")
    return Receipt(operation, "success", success, replayed=applied is False)


def load_config(path: Path) -> dict:
    """Read a local, non-secret configuration object; network model settings are ignored."""
    if path.exists():
        try:
            raw = json.loads(path.read_text(encoding="utf-8-sig"))
        except (ValueError, OSError) as exc:
            raise UserError("config.json 无法读取，请检查 JSON 格式。") from exc
        if not isinstance(raw, dict):
            raise UserError("config.json 必须是一个 JSON 对象。")
        return {key: value for key, value in raw.items() if key in {"ui"}}
    return {}


class Store:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS memories (id INTEGER PRIMARY KEY, text TEXT NOT NULL, created REAL NOT NULL);
                CREATE TABLE IF NOT EXISTS messages (id INTEGER PRIMARY KEY, role TEXT NOT NULL, content TEXT NOT NULL, source TEXT NOT NULL, created REAL NOT NULL);
                CREATE TABLE IF NOT EXISTS reminders (id INTEGER PRIMARY KEY, text TEXT NOT NULL, due REAL NOT NULL, acknowledged INTEGER NOT NULL DEFAULT 0);
                CREATE TABLE IF NOT EXISTS operation_requests (id TEXT PRIMARY KEY, fingerprint TEXT NOT NULL);
            """)
            db.execute("BEGIN IMMEDIATE")
            columns = {row["name"] for row in db.execute("PRAGMA table_info(reminders)")}
            if "duration" not in columns:
                db.execute("ALTER TABLE reminders ADD COLUMN duration INTEGER")
            if "repeat_rule" not in columns:
                db.execute("ALTER TABLE reminders ADD COLUMN repeat_rule TEXT")
            for key, value in {"name": "小满", "style": "gentle", "send_memory": False, "online": False,
                                  "mature": False}.items():
                db.execute("INSERT OR IGNORE INTO settings VALUES (?, ?)", (key, json.dumps(value, ensure_ascii=False)))
            db.execute("UPDATE settings SET value = ? WHERE key = 'name' AND value = ?",
                       (json.dumps("小满", ensure_ascii=False), json.dumps("团团", ensure_ascii=False)))

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def undo_last_exchange(self):
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            ids = [row[0] for row in db.execute("SELECT id FROM messages ORDER BY id DESC LIMIT 2")]
            for message_id in ids:
                db.execute("DELETE FROM messages WHERE id=?", (message_id,))
        return len(ids)

    def state(self) -> dict:
        with self.connect() as db:
            return {
                "settings": {r["key"]: json.loads(r["value"]) for r in db.execute("SELECT * FROM settings")},
                "memories": [dict(r) for r in db.execute("SELECT * FROM memories ORDER BY id DESC")],
                "messages": [dict(r) for r in db.execute("SELECT * FROM (SELECT * FROM messages ORDER BY id DESC LIMIT 100) ORDER BY id")],
                "reminders": [dict(r) for r in db.execute("SELECT * FROM reminders ORDER BY due")],
                "now": time.time(),
            }

    def apply_write(self, change, request=None):
        with self.connect() as db:
            if request:
                key, fingerprint = request
                inserted = db.execute("INSERT OR IGNORE INTO operation_requests VALUES (?, ?)", request)
                if inserted.rowcount == 0:
                    old = db.execute("SELECT fingerprint FROM operation_requests WHERE id=?", (key,)).fetchone()[0]
                    if old != fingerprint:
                        raise UserError("这次重试的内容已改变，请作为新操作发送。")
                    return False
            change(db)
        return True

    def memory(self, text: str, memory_id: int | None = None, request=None):
        def change(db):
            if memory_id is None:
                if not request:
                    db.execute("BEGIN IMMEDIATE")
                if db.execute("SELECT COUNT(*) FROM memories").fetchone()[0] >= 100:
                    raise UserError("最多保存 100 条记忆，请先整理已有记录。")
                db.execute("INSERT INTO memories(text, created) VALUES (?, ?)", (text, time.time()))
            elif db.execute("UPDATE memories SET text=? WHERE id=?", (text, memory_id)).rowcount == 0:
                raise UserError("这条记忆已不存在。")
        return self.apply_write(change, request)

    def reminder(self, text: str, due: float, request=None, repeat=""):
        def change(db):
            if not time.time() < due <= time.time() + 366 * 86400:
                raise UserError("提醒时间须在未来一年以内。")
            db.execute("INSERT INTO reminders(text, due, repeat_rule) VALUES (?, ?, ?)",
                       (text, due, repeat or None))
        return self.apply_write(change, request)

    def reminder_with_memory(self, text: str, due: float, memory_text: str, request=None, repeat=""):
        def change(db):
            if not time.time() < due <= time.time() + 366 * 86400:
                raise UserError("提醒时间须在未来一年以内。")
            db.execute("INSERT INTO reminders(text, due, repeat_rule) VALUES (?, ?, ?)",
                       (text, due, repeat or None))
            db.execute("INSERT INTO memories(text, created) VALUES (?, ?)", (memory_text, time.time()))
        return self.apply_write(change, request)

    def reminder_by_id(self, reminder_id):
        with self.connect() as db:
            return db.execute("SELECT * FROM reminders WHERE id=?", (reminder_id,)).fetchone()

    def snooze_reminder(self, reminder_id: int, minutes: int, request=None):
        def change(db):
            row = db.execute("SELECT due FROM reminders WHERE id=?", (reminder_id,)).fetchone()
            if row is None:
                raise UserError("这条提醒已不存在。")
            due = max(time.time(), row["due"]) + minutes * 60
            db.execute("UPDATE reminders SET due=?, acknowledged=0 WHERE id=?", (due, reminder_id))
        return self.apply_write(change, request)

    def update_reminder(self, text: str, due: float, reminder_id: int, request=None):
        def change(db):
            if not time.time() < due <= time.time() + 366 * 86400:
                raise UserError("提醒时间须在未来一年以内。")
            updated = db.execute("UPDATE reminders SET text=?, due=?, acknowledged=0 WHERE id=?",
                                 (text, due, reminder_id)).rowcount
            if updated == 0:
                raise UserError("这条提醒已不存在。")
        return self.apply_write(change, request)

    def timer(self, seconds: int, request=None):
        def change(db):
            if type(seconds) is not int or not 1 <= seconds <= 86400:
                raise UserError("倒计时请设为 1 秒至 24 小时。")
            db.execute("INSERT INTO reminders(text, due, duration) VALUES (?, ?, ?)",
                       ("倒计时 " + duration_label(seconds), time.time() + seconds, seconds))
        return self.apply_write(change, request)

    def timer_status(self):
        with self.connect() as db:
            timers = db.execute("SELECT id, text, due FROM reminders "
                                "WHERE duration IS NOT NULL AND acknowledged=0 ORDER BY due").fetchall()
        if not timers:
            return "当前没有倒计时。你可以说「倒计时5分钟」。"
        now = time.time()
        lines = []
        for timer in timers[:10]:
            remaining = math.ceil(timer["due"] - now)
            status = f"剩余 {duration_label(remaining)}" if remaining > 0 else "已到时间"
            lines.append(f"{timer['text']}（#{timer['id']}） · {status}")
        if len(timers) > 10:
            lines.append("其余倒计时可在面板查看。")
        return "\n".join(lines)

    def cancel_timer(self, timer_id, request=None):
        def change(db):
            if request is None:
                db.execute("BEGIN IMMEDIATE")
            now = time.time()
            if timer_id is None:
                active = db.execute("SELECT id FROM reminders WHERE duration IS NOT NULL "
                                    "AND acknowledged=0 AND due>? LIMIT 2", (now,)).fetchall()
                if len(active) > 1:
                    raise UserError("有多个倒计时。请在面板点「取消」，或说「取消倒计时 #编号」。")
                if not active:
                    raise UserError("当前没有正在运行的倒计时。")
                selected = active[0]["id"]
            else:
                selected = timer_id
            removed = db.execute("DELETE FROM reminders WHERE id=? AND duration IS NOT NULL AND due>? "
                                 "AND acknowledged=0", (selected, now))
            if not removed.rowcount:
                raise UserError("这个倒计时已结束或不存在。")
        return self.apply_write(change, request)

    def ack_reminder(self, reminder_id: int, request=None):
        import reminder_time
        def change(db):
            row = db.execute("SELECT * FROM reminders WHERE id=?", (reminder_id,)).fetchone()
            if row is None:
                raise UserError("找不到这条记录，请刷新面板核对。")
            db.execute("UPDATE reminders SET acknowledged=1 WHERE id=?", (reminder_id,))
            rule = row["repeat_rule"] if "repeat_rule" in row.keys() else None
            if rule:
                nxt = reminder_time.next_occurrence(row["due"], rule)
                if nxt:
                    db.execute("INSERT INTO reminders(text, due, repeat_rule) VALUES (?, ?, ?)",
                               (row["text"], nxt, rule))
        return self.apply_write(change, request)

    def change_record(self, kind: str, change: str, record_id: int, request=None):
        commands = {
            ("memory", "delete"): "DELETE FROM memories WHERE id=?",
            ("reminder", "delete"): "DELETE FROM reminders WHERE id=?",
            ("reminder", "ack"): "UPDATE reminders SET acknowledged=1 WHERE id=?",
        }
        def write(db):
            if db.execute(commands[kind, change], (record_id,)).rowcount == 0:
                raise UserError("找不到这条记录，请刷新面板核对。")
        return self.apply_write(write, request)

    def exchange(self, message: str, reply: str, source: str):
        with self.connect() as db:
            db.executemany("INSERT INTO messages(role,content,source,created) VALUES (?,?,?,?)", [("user", message, source, time.time()), ("assistant", reply, source, time.time())])
            messages = [dict(r) for r in db.execute(
                "SELECT * FROM (SELECT * FROM messages ORDER BY id DESC LIMIT 100) ORDER BY id")]
        # Return only after commit, with IDs so polling cannot duplicate replies.
        return messages

    def update_settings(self, changes):
        with self.connect() as db:
            db.executemany("UPDATE settings SET value=? WHERE key=?",
                           [(json.dumps(value, ensure_ascii=False), key) for key, value in changes.items()])

    def sync_memories(self, before, after):
        removed, added = before - after, after - before
        with self.connect() as db:
            existing = {row["text"] for row in db.execute("SELECT text FROM memories")}
            for value in removed:
                db.execute("DELETE FROM memories WHERE text=?", (value,))
            for value in added - existing:
                if db.execute("SELECT COUNT(*) FROM memories").fetchone()[0] >= 100:
                    raise UserError("记忆已达 100 条上限，请先整理后再添加。")
                db.execute("INSERT INTO memories(text, created) VALUES (?, ?)", (value, time.time()))


def clean_text(value, max_length=2000):
    if not isinstance(value, str) or not value.strip():
        raise UserError("请输入内容。")
    value = value.strip()
    if len(value) > max_length:
        raise UserError(f"内容最多 {max_length} 个字。")
    return value


class Pet:
    def __init__(self, store: Store, config: dict | None = None, model_runner=None, *, verify_receipts=False, guard_context=False, controller_factory=None, review_pending_status=False, web_search=None):
        self.store = store
        self.model_runner = model_runner
        self.verify_receipts = verify_receipts
        self.review_pending_status = review_pending_status
        self.guard_context = guard_context
        self.controller_factory = controller_factory
        self.web_search = web_search
        self.chat_lock = threading.Lock()
        import mood
        mood.bind(store.path.parent)

    @property
    def configured(self):
        return self.model_runner is not None


    def state(self):
        state = self.store.state()
        state["model"] = {
            "configured": self.configured,
            "ready": getattr(self.model_runner, "ready", True) is not False if self.configured else False,
            "mode": getattr(self.model_runner, "mode", "local") if self.configured else "demo",
            "name": getattr(self.model_runner, "name", "本地 v6r5 候选") if self.configured else "离线演示",
            "audience_modes": bool(getattr(self.model_runner, "audience_modes", False)),
            "web_search": self.web_search.scope if self.web_search else None,
        }
        return state

    @trace_chat
    def chat(self, message: str, request=None):
        if not self.chat_lock.acquire(blocking=False):
            raise UserError("上一条消息还在回复中，请稍等。")
        try:
            if self.verify_receipts:
                from alarm_boundary import alarm_reply, claims_unavailable_execution
                from receipt_boundary import blocked_operation, model_claims_execution, reported_status_reply

            source = "local"
            history = []
            safety = None
            receipt = None
            search_reply = None
            knowledge_reply = False
            remember = memory_capture.remember_text(message)
            reminder = reminder_time.parse(message)
            if remember:
                content = remember
                receipt = operation_receipt("memory.save", "保存记忆",
                    lambda: self.store.memory(clean_text(content, 500), request=request),
                    f"已保存到本机记忆：{content}。你可以在记忆面板修改或删除。")
            elif message.rstrip("？?。") in ("你记住了什么", "你记住了我什么"):
                state = self.store.state()
                reply = "现在保存了：\n" + "\n".join("· " + r["text"] for r in state["memories"]) if state["memories"] else "还没有保存记忆。你可以说‘记住：我喜欢天文学’。"
            elif message.strip() in ("打开记忆面板", "记忆面板", "看看记忆"):
                reply = "点页面上的「记忆」按钮就能打开记忆面板；也可以说「你记住了什么」让我把记录念出来。"
            elif reminder:
                due_at, content = reminder
                if due_at <= time.time() + 1:
                    receipt = Receipt("reminder.create", "failed",
                                      "提醒时间要晚于现在，请换个时间，例如「20分钟后提醒我关火」。")
                    due_at = None
                label = reminder_time.describe(due_at) if due_at else ""

                if due_at:
                    repeat = reminder_time.parse_repeat(message)
                    repeat_label = {"daily": "，每天重复", "weekdays": "，每个工作日重复",
                                    "weekend": "，每周末重复"}.get(repeat, "，每周重复" if repeat else "")
                    receipt = operation_receipt("reminder.create", "设置提醒",
                        lambda: self.store.reminder_with_memory(
                            clean_text(content, 200), due_at,
                            clean_text(f"提醒：{content}（{label}）", 500), request, repeat=repeat),
                        f"已设置提醒：{label}，{content}{repeat_label}。已同时存进长期记忆，可在记忆面板修改。")
            elif not reminder and re.search(r"(?:提醒我|叫我)", message) and not re.search(r"(?:提醒我什么|提醒过我)", message):
                reply = "要什么时候提醒你？可以说「明天8点提醒我开会」或「20分钟后提醒我关火」。"
            elif timer := timer_intent(message):
                mode, value = timer
                if mode == "status":
                    reply = self.store.timer_status()
                elif mode == "cancel":
                    receipt = self.cancel_timer(value, request)
                elif value is None:
                    reply = "请告诉我要计时多久，例如「倒计时1分30秒」。支持 1 秒至 24 小时。"
                else:
                    receipt = self.start_timer(value, request)
            elif clock := clock_reply(message, time.time()):
                reply = clock
            elif self.verify_receipts and (alarm := alarm_reply(message, self.local_alarm_history)):
                receipt = Receipt("alarm", "not_executed", alarm)
            elif self.verify_receipts and (blocked := blocked_operation(message)):
                receipt = Receipt(blocked[0], "not_executed", blocked[1])
            elif weather := self.weather_request(message):
                reply, available = weather
                source = "weather" if available else "local"
            elif self.configured:
                from petlm.behavior_state import BehaviorController

                state = self.store.state()
                history = []
                model_source = getattr(self.model_runner, "source", "local_model")
                sources = {model_source, "local", "local_plan", "local_dialogue"} if self.verify_receipts else {model_source, "local_plan", "local_dialogue"}
                # Walk adjacent rows so a truncated history cannot shift the pairing.
                for u, a in zip(state["messages"], state["messages"][1:]):
                    if u["source"] == a["source"] and u["source"] in sources and u["role"] == "user" and a["role"] == "assistant":
                        history.append((u["content"], a["content"]))
                if self.controller_factory is not None:
                    controller = self.controller_factory()
                elif self.guard_context:
                    from context_guard import ContextController
                    controller = ContextController()
                else:
                    controller = BehaviorController(
                        care_revision=getattr(self.model_runner, "care_revision", False),
                        care_contract=getattr(self.model_runner, "care_contract", False),
                    )
                allowed_memory = not self.verify_receipts or state["settings"]["send_memory"]
                controller.state.long_term_memory = {
                    row["text"]: row["text"] for row in state["memories"]} if allowed_memory else {}
                before = set(controller.state.long_term_memory)
                memories = [row["text"] for row in state["memories"][:20]] if state["settings"]["send_memory"] else ()
                safety = controller._safety(history if self.guard_context else history[-6:], message) if self.verify_receipts else None
                report = None
                if not safety and self.verify_receipts and not independent_share(message):
                    if self.review_pending_status:
                        from pending_status import pending_status_reply
                        report = pending_status_reply(history[-6:], message)
                    if report is None:
                        report = reported_status_reply(history[-6:], message)
                if safety:
                    reply = ("我没有移动。当前文字版没有连接移动设备。"
                             if controller.state.motion_state == "safety_stop" else safety)
                elif report is not None:
                    reply = report
                else:
                    if getattr(self.model_runner, "ready", True) is False:
                        raise UserError("本地模型正在加载或暂未连接，请稍后重试。时钟、计时和记忆面板仍可使用。")
                    style = state["settings"]["style"]
                    if style in AUDIENCE_STYLES and not getattr(self.model_runner, "audience_modes", False):
                        style = "gentle"
                    web_search = self.web_search if state["settings"]["online"] else None
                    from public_search import EXPLICIT
                    import knowledge_guard
                    import child_safety
                    import child_tone
                    import recommend
                    import adult_tone
                    import text_library
                    knowledge_question = knowledge_guard.asks_about_work(message)
                    previous_question = next((row["content"] for row in reversed(state["messages"])
                                              if row["role"] == "user"), "")
                    challenged = (not knowledge_question and knowledge_guard.is_challenge(message)
                                  and knowledge_guard.asks_about_work(previous_question))
                    if (child_reply := child_safety.reply(message, style)):
                        reply = child_reply
                        knowledge_reply = True
                    elif (rec := recommend.reply(message, style, allow_mature=state["settings"].get("mature", False))):
                        reply = rec
                        knowledge_reply = True
                    elif (lib := text_library.lookup(message, style)):
                        reply = lib
                        knowledge_reply = True
                    elif style == "child" and web_search is None and (knowledge_question or child_safety.work_question(message)):
                        reply = child_safety.OFFLINE_WORK
                        knowledge_reply = True
                    elif knowledge_question and web_search is None:
                        reply = knowledge_guard.offline_reply(message)
                        knowledge_reply = True
                    elif knowledge_question and web_search is not None:
                        search_reply = web_search.reply(message, "", style, self.model_runner.generate)
                        if search_reply is None:
                            reply = knowledge_guard.honest_reply(message, "failed")
                            knowledge_reply = True
                        else:
                            reply = search_reply
                    elif challenged:
                        knowledge_reply = True
                        search_reply = (web_search.reply(previous_question, "", style, self.model_runner.generate)
                                        if web_search is not None else None)
                        reply = search_reply or knowledge_guard.challenge_reply(
                            previous_question, lookup_available=self.web_search is not None)
                    elif self.web_search and not web_search and EXPLICIT.match(message):
                        reply = "当前是离线模式。切换到联网模式后，再发一次要查的问题。"
                    elif web_search and web_search.should_check_first(message, style):
                        search_reply = web_search.reply(message, "", style, self.model_runner.generate)
                        if search_reply is not None:
                            reply = search_reply
                        elif knowledge_question:
                            reply = knowledge_guard.honest_reply(message, "failed")
                            knowledge_reply = True
                        else:
                            reply = "这次没有查到可用的公开资料，请稍后再试。"
                    else:
                        reply = self.model_runner.reply(
                            history[-6:], message, controller, memories,
                            name=state["settings"]["name"], style=style,
                        )
                        if web_search:
                            search_reply = web_search.reply(message, reply, style, self.model_runner.generate)
                        if style == "child":
                            reply = child_tone.finalize(reply)
                            reply = child_safety.sanitize(reply)
                        elif style == "adult":
                            reply = adult_tone.finalize(reply)
                        if knowledge_question:
                            reply = knowledge_guard.with_caveat(reply)
                    if search_reply is not None:
                        reply = search_reply
                if self.verify_receipts:
                    if report is None and (claims_unavailable_execution(reply)
                                           or model_claims_execution(reply, message, history)):
                        receipt = Receipt("chat", "not_executed",
                                          "我没有通过这条对话执行操作。记忆和提醒请以面板显示为准。")
                    else:
                        source = ("local" if knowledge_reply else "web_search" if search_reply is not None else
                                  controller.last_source if controller.last_source in ('local_plan','local_dialogue') else model_source)
                elif controller.last_source == "memory_state_machine":
                    after = set(controller.state.long_term_memory)
                    if before != after:
                        receipt = operation_receipt("memory.update", "更新记忆",
                            lambda: self.store.sync_memories(before, after),
                            "已按你的请求更新本机记忆。你可以在记忆面板核对。")
                    elif reply.startswith(("已按", "已将", "我会删除", "我会把")):
                        reply = "本机记忆没有变化。请在记忆面板核对对应条目。"
                if receipt is None and not self.verify_receipts:
                    source = ("local" if knowledge_reply else "web_search" if search_reply is not None else
                              controller.last_source if controller.last_source in ('local_plan','local_dialogue') else model_source)
            else:
                source = "demo"
                reply = "我在这里陪你。当前是离线演示，还没有加载本地模型；你仍可以试试‘记住：我喜欢天文学’或‘1分钟后提醒我喝水’。"
            if receipt is not None:
                if receipt.replayed:
                    return {"reply": receipt.reply, "source": source, "receipt": asdict(receipt), "logged": False}
                try:
                    messages = self.store.exchange(message, receipt.reply, source)
                except sqlite3.Error:
                    # A chat log write must not replace the actual operation receipt.
                    return {"reply": receipt.reply, "source": source, "receipt": asdict(receipt), "logged": False}
                return {"reply": receipt.reply, "source": source, "receipt": asdict(receipt), "logged": True, "messages": messages}
            if self.verify_receipts and not safety and source not in ("weather",):
                reply = RequestContract.create(history, message).finalize(reply)
            if self.verify_receipts and not safety and source not in ('weather','web_search') and not self.store.state()['settings']['online'] and offline_offer(reply):
                reply = '当前是离线模式，我没有进行联网查询。你可以切换联网模式后再查询；离线时我只能根据已有信息提供文字说明。'
            messages = self.store.exchange(message, reply, source)
            return {"reply": reply, "source": source, "messages": messages}
        finally:
            import mood
            mood.save()
            self.chat_lock.release()

    def start_timer(self, seconds, request):
        if type(seconds) is not int or not 1 <= seconds <= 86400:
            raise UserError("倒计时请设为 1 秒至 24 小时。")
        return operation_receipt("timer.start", "启动倒计时",
                                 lambda: self.store.timer(seconds, request),
                                 f"已开始{duration_label(seconds)}倒计时。请保持小满窗口开启。")

    def cancel_timer(self, timer_id, request):
        if timer_id is not None and (type(timer_id) is not int or not 0 < timer_id < 2**63):
            raise UserError("倒计时编号无效。")
        return operation_receipt("timer.cancel", "取消倒计时",
                                 lambda: self.store.cancel_timer(timer_id, request), "已取消倒计时。")

    def weather_request(self, message):
        intent = local_weather.weather_intent(message)
        if intent is None:
            if not local_weather.valid_city(message):
                return None
            with self.store.connect() as db:
                previous = db.execute("SELECT role, content, source FROM messages ORDER BY id DESC LIMIT 2").fetchall()
            if (len(previous) != 2 or previous[0]["role"] != "assistant"
                    or previous[0]["content"] != local_weather.FORECAST_QUERY
                    or previous[0]["source"] != "local"
                    or previous[1]["role"] != "user" or previous[1]["source"] != "local"):
                return None
            previous_intent = local_weather.weather_intent(previous[1]["content"])
            if previous_intent is None:
                return None
            intent = message, previous_intent[1]
        if not self.web_search or not self.store.state()["settings"]["online"]:
            return "请切换到联网模式后再查天气。", False
        city, when = intent
        if not local_weather.valid_city(city):
            return local_weather.FORECAST_QUERY, False
        return local_weather.forecast(city, when)

    def local_alarm_history(self):
        with self.store.connect() as db:
            rows = db.execute("SELECT role, content, source FROM messages ORDER BY id DESC LIMIT 6").fetchall()
        recent = []
        for answer, user in zip(rows[::2], rows[1::2]):
            if user["source"] != "local" or answer["source"] != "local":
                break
            if (user["role"], answer["role"]) != ("user", "assistant"):
                break
            recent.append((user["content"], answer["content"]))
        return recent[::-1]


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, pet):
        super().__init__(address, Handler)
        self.pet = pet
        self.token = secrets.token_urlsafe(32)
        self.companion = Companion()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_args):
        # Do not print chats, model responses or credentials to the console.
        pass

    def send_data(self, status, body, content_type="application/json; charset=utf-8"):
        data = body.encode("utf-8") if isinstance(body, str) else json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Pet-Diagnostics", "reply-timing-v1")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'")
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def allowed(self):
        port = self.server.server_address[1]
        hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        if self.headers.get("Host") not in hosts:
            return False
        origin = self.headers.get("Origin")
        return not origin or origin in {"http://" + host for host in hosts}

    def do_GET(self):
        if not self.allowed():
            return self.send_data(403, {"error": "仅允许本机页面访问。"})
        route = urlsplit(self.path).path
        if route in {"/api/state", "/api/companion/state"}:
            if self.headers.get("X-Pet-Token") != self.server.token:
                return self.send_data(403, {"error": "请刷新页面后重试。"})
            if route == "/api/companion/state":
                return self.send_data(200, self.server.companion.state())
            return self.send_data(200, self.server.pet.state())
        assets = {"/": ("index.html", "text/html; charset=utf-8"), "/app.js": ("app.js", "text/javascript; charset=utf-8"), "/clock_zone.js": ("clock_zone.js", "text/javascript; charset=utf-8"), "/style.css": ("style.css", "text/css; charset=utf-8")}
        assets.update({
            "/companion": ("companion.html", "text/html; charset=utf-8"),
            "/companion.css": ("companion.css", "text/css; charset=utf-8"),
            "/companion.js": ("companion.js", "text/javascript; charset=utf-8"),
            "/companion_bridge.js": ("companion_bridge.js", "text/javascript; charset=utf-8"),
        })
        if route not in assets:
            return self.send_data(404, {"error": "页面不存在。"})
        name, mime = assets[route]
        body = (ROOT / "static" / name).read_text(encoding="utf-8")
        if name in {"index.html", "companion.html"}:
            body = body.replace("__PET_TOKEN__", self.server.token)
        self.send_data(200, body, mime)

    def do_POST(self):
        try:
            length = int(self.headers.get("Content-Length", "0"))
            route = urlsplit(self.path).path
            limit = 960044 if route == "/api/voice" else 16000
            if length <= 0 or length > limit:
                raise UserError("请求大小不符合要求。")
            self.connection.settimeout(10)
            raw = self.rfile.read(length)
            # Drain a bounded request before rejecting it, avoiding a TCP reset on Windows.
            if not self.allowed() or self.headers.get("X-Pet-Token") != self.server.token:
                return self.send_data(403, {"error": "请从本机页面操作，或刷新页面后重试。"})
            if route == "/api/voice":
                try:
                    return self.send_data(200, offline_voice.transcribe(raw))
                except ValueError as exc:
                    raise UserError(str(exc)) from exc
            data = json.loads(raw)
            if not isinstance(data, dict):
                raise UserError("请求内容格式错误。")
            route = urlsplit(self.path).path
            key = self.headers.get("X-Pet-Request")
            request = None
            if key is not None:
                if not re.fullmatch(r"[a-f0-9-]{36}", key):
                    raise UserError("请求编号无效。")
                signature = json.dumps([route, data], ensure_ascii=True, sort_keys=True, separators=(",", ":"))
                request = (key, hashlib.sha256(signature.encode("ascii")).hexdigest())
            result = self.action(route, data, request)
            if isinstance(result, Receipt):
                status = {"success": 200, "failed": 400, "pending": 503}[result.status]
                self.send_data(status, {"ok": status == 200, "receipt": asdict(result),
                                       **({"error": result.reply} if status != 200 else {})})
            else:
                self.send_data(200, result or {"ok": True})
        except (UserError, ValueError, TypeError, KeyError, OverflowError) as exc:
            self.send_data(400, {"error": str(exc) if isinstance(exc, UserError) else "请求内容格式错误，请检查后重试。"})
        except Exception:
            self.send_data(500, {"error": "本地服务处理失败，请稍后重试。"})

    @trace_action
    def action(self, route, data, request=None):
        pet = self.server.pet
        store = pet.store
        if route == "/api/companion/event":
            try:
                return self.server.companion.event(data)
            except ValueError as exc:
                raise UserError(str(exc)) from exc
        if route == "/api/chat":
            return pet.chat(clean_text(data.get("text")), request)
        if route == "/api/weather":
            if not pet.web_search or not store.state()["settings"].get("online"):
                raise UserError("天气查询需要先切换到联网模式。")
            city = clean_text(data.get("city"), 24)
            when = clean_text(data.get("when", "今天"), 12)
            if when not in {"现在", "今天", "明天", "后天", "未来三天"}:
                raise UserError("请选择现在、今天、明天、后天或未来三天。")
            if not local_weather.valid_city(city):
                raise UserError("请输入公开的城市名称，不要填写住址或当前位置。")
            reply, available = local_weather.forecast(city, when)
            if not available:
                raise UserError(reply)
            store.exchange(f"查询{city}{when}天气", reply, "weather")
            return {"reply": reply, "source": "weather"}
        if route == "/api/chat-mode":
            if not data or data.keys() - {"style", "online"}:
                raise UserError("请选择可用的模式。")
            if "style" in data and (not isinstance(data["style"], str) or data["style"] not in AUDIENCE_STYLES
                                    or not getattr(pet.model_runner, "audience_modes", False)):
                raise UserError("当前模型不支持该对话模式。")
            if "online" in data and (type(data["online"]) is not bool or (data["online"] and not pet.web_search)):
                raise UserError("联网模式不可用。")
            store.update_settings(data)
            return {"settings": store.state()["settings"]}
        if route == "/api/settings":
            name = clean_text(data.get("name"), 12)
            style = data.get("style")
            styles = STYLES | AUDIENCE_STYLES if getattr(pet.model_runner, "audience_modes", False) else STYLES
            if not isinstance(style, str) or style not in styles or type(data.get("send_memory")) is not bool:
                raise UserError("宠物设置无效。")
            changes = {"name": name, "style": style, "send_memory": data["send_memory"]}
            if "mature" in data:
                if type(data["mature"]) is not bool:
                    raise UserError("宠物设置无效。")
                changes["mature"] = data["mature"]
            store.update_settings(changes)
            return {"settings": store.state()["settings"]}
        elif route == "/api/memory":
            mid = int(data["id"]) if data.get("id") is not None else None
            label = "保存记忆" if mid is None else "修改记忆"
            return operation_receipt("memory.save" if mid is None else "memory.update", label,
                lambda: store.memory(clean_text(data.get("text"), 500), mid, request),
                "记忆已保存。你可以在记忆面板核对。")
        elif route == "/api/reminder":
            due = float(data["due"])
            return operation_receipt("reminder.create", "设置提醒",
                lambda: store.reminder(clean_text(data.get("text"), 200), due, request),
                "提醒已设置，请保持页面和服务运行。")
        elif route == "/api/reminder/update":
            due = float(data["due"])
            return operation_receipt("reminder.update", "修改提醒",
                lambda: store.update_reminder(clean_text(data.get("text"), 200), due,
                                              int(data["id"]), request),
                "提醒已更新。")
        elif route == "/api/timer":
            return pet.start_timer(data.get("seconds"), request)
        elif route == "/api/timer/cancel":
            return pet.cancel_timer(data.get("id"), request)
        elif route == "/api/reminder/ack":
            return operation_receipt("reminder.ack", "确认提醒",
                lambda: store.ack_reminder(int(data["id"]), request), "已确认收到这条提醒。")
        elif route == "/api/reminder/snooze":
            minutes = int(data.get("minutes", 10))
            return operation_receipt("reminder.snooze", "稍后提醒",
                lambda: store.snooze_reminder(int(data["id"]), minutes, request),
                f"好的，{minutes} 分钟后再提醒你。")
        elif route in ("/api/memory/delete", "/api/reminder/delete"):
            _, _, kind, change = route.split("/")
            record_id = int(data["id"])
            label, success = {
                ("memory", "delete"): ("删除记忆", "记忆已删除。原聊天记录仍会保留。"),
                ("reminder", "delete"): ("删除提醒", "提醒已删除。"),
                ("reminder", "ack"): ("确认提醒", "已确认收到这条提醒。"),
            }[kind, change]
            return operation_receipt(f"{kind}.{change}", label,
                lambda: store.change_record(kind, change, record_id, request), success)
        elif route == "/api/messages/undo":
            deleted = store.undo_last_exchange()
            return {"deleted": deleted, "messages": store.state()["messages"]}
        elif route == "/api/messages/clear":
            with store.connect() as db:
                db.execute("DELETE FROM messages")
        else:
            raise UserError("操作不存在。")


def main():
    parser = argparse.ArgumentParser(description="独立虚拟宠物，不训练模型，不修改父项目。")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    model = parser.add_mutually_exclusive_group()
    model.add_argument("--local-model", action="store_true", help="加载已冻结的 v6r5 本地候选")
    model.add_argument("--qwen-preview", action="store_true", help="连接本机 Qwen 文字试聊")
    model.add_argument("--qwen-context-preview", action="store_true", help="连接本机 Qwen，开启多轮条件核对")
    model.add_argument("--qwen-placement-preview", action="store_true", help="连接本机 Qwen，核对明确的物品去向")
    model.add_argument("--qwen-facts-preview", action="store_true", help="连接本机 Qwen，核对明确去向、未来计划和冲突记录")
    model.add_argument("--qwen-negation-preview", action="store_true", help="连接本机 Qwen，逐项核对肯定与否定的去向")
    model.add_argument("--qwen-text-review-preview", action="store_true", help="连接本机 Qwen，检查最新条件并拦截未保存的记忆回执")
    model.add_argument("--qwen-evidence-preview", action="store_true", help="使用本机 Qwen 核对多轮用户证据")
    model.add_argument("--qwen-receipt-preview", action="store_true", help="由应用执行操作并返回回执")
    model.add_argument("--qwen-generalization-preview", action="store_true", help="独立开发候选：简短提示与跨轮风险状态")
    parser.add_argument("--dialogue-candidate", action="store_true", help="在回执预览中试用对话修订")
    parser.add_argument("--status-candidate", action="store_true", help="试用外部待处理状态核对")
    parser.add_argument("--writing-candidate", action="store_true", help="试用文字请求核对")
    parser.add_argument("--source-candidate", action="store_true", help="试用原文核对")
    parser.add_argument("--grounded-writing", action="store_true", help="试用按用户原话核对的成稿")
    parser.add_argument("--practical-followup", action="store_true", help="试用日常追问的条件和顺序核对")
    parser.add_argument("--care-advice", action="store_true", help="试用家庭清洁、收纳和材料处理建议")
    parser.add_argument("--care-revision", action="store_true", help="试用修订后的家庭护理和代写核对")
    parser.add_argument("--care-contract", action="store_true", help="试用产品说明逐项核对")
    parser.add_argument("--causal-sentence", action="store_true", help="支持一句话解释原因")
    parser.add_argument("--current-question", action="store_true", help="隔离历史背景，只回答本轮问题")
    parser.add_argument("--web-search", action="store_true", help="允许查找公开资料，模型继续在本机运行")
    args = parser.parse_args()
    if args.web_search and not (args.qwen_receipt_preview and args.current_question):
        parser.error("--web-search 需要 --qwen-receipt-preview 和 --current-question")
    if args.care_contract and not args.care_revision:
        parser.error("--care-contract 需要 --care-revision")
    if args.care_revision and not args.care_advice:
        parser.error("--care-revision 需要 --care-advice")
    if args.care_advice and not args.practical_followup:
        parser.error("--care-advice 需要 --practical-followup")
    if args.practical_followup and not args.grounded_writing:
        parser.error("--practical-followup 需要 --grounded-writing")
    if args.grounded_writing and not args.source_candidate:
        parser.error("--grounded-writing 需要 --source-candidate")
    if args.source_candidate and not args.writing_candidate:
        parser.error("--source-candidate 需要 --writing-candidate")
    if args.writing_candidate and not args.qwen_receipt_preview:
        parser.error("--writing-candidate 需要 --qwen-receipt-preview")
    if args.status_candidate and not args.qwen_receipt_preview:
        parser.error("--status-candidate 需要 --qwen-receipt-preview")
    if args.dialogue_candidate and not args.qwen_receipt_preview:
        parser.error("--dialogue-candidate 需要 --qwen-receipt-preview")
    try:
        if (args.qwen_preview or args.qwen_context_preview or args.qwen_placement_preview
                or args.qwen_facts_preview or args.qwen_negation_preview or args.qwen_text_review_preview
                or args.qwen_evidence_preview or args.qwen_receipt_preview or args.qwen_generalization_preview):
            from qwen_preview import QwenPreview
            model_runner = QwenPreview(check_context=args.qwen_context_preview,
                                       resolve_placement=args.qwen_placement_preview, check_facts=args.qwen_facts_preview,
                                       check_negation=args.qwen_negation_preview,
                                       check_latest=args.qwen_text_review_preview or args.qwen_evidence_preview or args.qwen_receipt_preview,
                                       review_evidence=args.qwen_evidence_preview or args.qwen_receipt_preview,
                                       dialogue_candidate=args.dialogue_candidate,
                                       writing_candidate=args.writing_candidate,
                                       source_candidate=args.source_candidate,
                                       grounded_writing=args.grounded_writing,
                                       practical_followup=args.practical_followup,
                                       care_advice=args.care_advice, care_revision=args.care_revision,
                                       care_contract=args.care_contract, causal_sentence=args.causal_sentence,
                                       current_question=args.current_question, monitor_readiness=True)
            if args.qwen_generalization_preview:
                from generalization_preview import GeneralizationPreview
                model_runner = GeneralizationPreview()
        elif args.local_model:
            from local_model import LocalPetModel
            model_runner = LocalPetModel()
        else:
            model_runner = None
        web_search = None
        if args.web_search:
            from public_search import PublicSearch
            web_search = PublicSearch(os.environ.get("XIAOMAN_BRAVE_API_KEY", "").strip())
        pet = Pet(Store(args.data_dir / "pet.sqlite3"), model_runner=model_runner,
                  verify_receipts=args.qwen_receipt_preview or args.qwen_generalization_preview,
                  guard_context=args.qwen_generalization_preview,
                  review_pending_status=args.status_candidate, web_search=web_search)
        server = Server(("127.0.0.1", args.port), pet)
    except (UserError, OSError) as exc:
        parser.exit(1, f"启动失败：{exc}\n")
    except (ImportError, RuntimeError, ValueError, KeyError) as exc:
        parser.exit(1, f"本地模型未能启动：{exc}\n")
    print(f"虚拟宠物已启动：http://127.0.0.1:{server.server_address[1]}", flush=True)
    print(f"模式：{pet.state()['model']['name']}", flush=True)
    print("在浏览器打开上面的地址；按 Ctrl+C 停止。提醒需要服务和页面持续运行。", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
