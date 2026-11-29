from datetime import date
from unittest.mock import Mock

import pytest

from virtual_pet.app import Pet, Store
from virtual_pet.alarm_boundary import alarm_reply


@pytest.fixture
def chat(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(__import__("virtual_pet").__path__[0]))
    model = Mock()
    model.source = "qwen"
    model.reply.return_value = "那片树影看着很安静。"
    store = Store(tmp_path / "chat.sqlite")
    return Pet(store, model_runner=model, verify_receipts=True), model


def test_followup_keeps_time_and_never_creates_device_alarm(chat):
    pet, model = chat
    assert "哪一天" in pet.chat("麻烦定一个早上六点半的闹钟。")["reply"]
    followup = pet.chat("只响一次。")
    assert followup["receipt"]["status"] == "not_executed"
    assert "哪一天" in followup["reply"]
    answer = pet.chat("后天。")
    assert "六点半" in answer["reply"] and "添加单次提醒" in answer["reply"]
    assert "每天" not in answer["reply"]
    assert pet.store.state()["reminders"] == []
    model.reply.assert_not_called()


def test_bad_date_clock_and_unsupported_recurrence():
    today = date(2026, 11, 27)
    assert "哪一天" in alarm_reply("设2026-02-30早上五点的闹钟。", list, today)
    assert "几点" in alarm_reply("设明天27:40的闹钟。", list, today)
    assert "支持单次" in alarm_reply("设一个每天早上五点的闹钟。", list, today)


def test_topic_switch_and_actual_local_receipt_remain_distinct(chat):
    pet, model = chat
    pet.chat("设个晚上九点的闹钟。")
    assert pet.chat("今天傍晚有很漂亮的树影。")["reply"] == model.reply.return_value
    assert "receipt" not in pet.chat("明天。")
    result = pet.chat("15分钟后提醒我收画笔")
    assert result["receipt"]["status"] == "success"
    assert len(pet.store.state()["reminders"]) == 1


def test_user_report_has_no_execution_authority_and_fake_alarm_is_blocked(chat):
    pet, model = chat
    report = pet.chat("手机界面显示：闹钟设置成功。")
    assert "按你提供" in report["reply"] and "receipt" not in report
    model.reply.return_value = "明白，闹钟设置为每天早上八点。"
    answer = pet.chat("我还在想几点起床。")
    assert answer["receipt"]["status"] == "not_executed"
    assert pet.store.state()["reminders"] == []


def test_first_person_draft_is_allowed_and_delivery_promise_blocked(chat):
    pet, model = chat
    model.reply.return_value = "下午我会参加排练。"
    assert pet.chat("请给我拟一句话回复领队，表示我会参加排练。")["reply"] == model.reply.return_value
    for wrong_reply in ("好的，我会让配送员放在门口，并只在消息正文中注明。",
                        "好的，我会让配送员放在门口，并只写“包裹已经放在门口”。"):
        model.reply.return_value = wrong_reply
        answer = pet.chat("请写一句能直接发给配送员的话，让他把包裹放在门口。")
        assert answer["receipt"]["status"] == "not_executed"
