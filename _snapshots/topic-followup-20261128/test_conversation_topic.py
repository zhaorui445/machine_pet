from pathlib import Path
import sys
from unittest.mock import Mock
import pytest

PROJECT = Path(r"E:\机器")
APP = Path(__file__).resolve().parent / "candidate/virtual_pet"
sys.path[:0] = [str(APP), str(PROJECT)]
from conversation_topic import resolve
from qwen_preview import QwenPreview
from petlm.behavior_state import BehaviorController
from app import Pet, Store


@pytest.mark.parametrize("question", ["来点推荐", "给几个具体的", "推荐两种吧", "换几个看看", "还有别的选择吗", "简单点推荐两个"])
def test_short_requests_follow_latest_user_topic(question):
    history = [("想看宇宙入门读物", "可以看天文书。"), ("今晚吃什么？不吃辣。", "可以煮面。")]
    frame, clarification = resolve(history, question)
    assert clarification is None and frame.anchor == history[-1][0]
    assert frame.source_turn == 2
    assert "天文" not in frame.instruction()


def test_conditions_keep_user_sources_and_chronological_updates():
    history = [("晚饭预算五十元，不吃辣。", "好的。"), ("预算改成二十元，其余不变。", "你现在有三十元。"), ("不要豆腐。", "好的。")]
    frame, _ = resolve(history, "推荐两种吧")
    assert frame.anchor == history[0][0]
    assert [r["user_quote"] for r in frame.updates] == [history[1][0], history[2][0]]
    assert "三十元" not in frame.instruction()


def test_explicit_new_topic_does_not_inherit_old_conditions():
    history = [("晚饭不吃辣", "可以吃面"), ("想看温馨电影，不看恐怖片", "可以看家庭电影")]
    frame, _ = resolve(history, "换几个看看")
    assert frame.anchor == history[-1][0] and not frame.updates
    assert "不吃辣" not in frame.instruction()
    assert resolve(history, "推荐一本植物科普书") == (None, None)


def test_missing_topic_and_explicit_reset_clarify_without_guessing():
    assert resolve([], "来点推荐")[1] == "你想要哪方面的推荐？"
    assert resolve([("你好", "建议你看天文书")], "来点推荐")[0] is None
    assert resolve([("晚饭吃什么", "吃面"), ("换个话题吧", "好")], "来点推荐")[0] is None
    frame, text = resolve([("换个话题，推荐喜剧电影", "可以看喜剧")], "换几个看看")
    assert frame and text is None and "电影" in frame.anchor


def test_two_different_requests_need_clarification():
    assert resolve([("帮我推荐一部电影，也推荐一本书", "给你电影和书各一个")], "换几个看看")[1]


def test_ordinal_reference_is_not_converted_to_user_fact():
    frame, _ = resolve([("晚饭吃什么", "1. 番茄面。2. 米饭。")], "第二个怎么做")
    assert frame.reference == "1. 番茄面。2. 米饭。"
    assert frame.anchor == "晚饭吃什么"


def test_long_conditions_request_resubmission_instead_of_truncating():
    assert resolve([("晚饭吃什么？" + "对花生过敏。" * 400, "好的")], "来点推荐")[1]


def preview():
    return QwenPreview(check_latest=True, review_evidence=True, current_question=True)


def test_prompt_preserves_user_topic_even_if_last_assistant_is_oversized():
    model = preview()
    model.generate = Mock(return_value=("可以选择鸡蛋羹和清粥。", "stop"))
    model.reply([("早餐吃什么？我对花生过敏。", "很长的旧回答。" * 500)], "来点推荐", BehaviorController(), ["喜欢天文书"], style="adult")
    prompt = model.generate.call_args.args[0]
    assert "早餐吃什么" in prompt[0]["content"] and "花生过敏" in prompt[0]["content"]
    assert prompt[-1]["content"] == "来点推荐"
    assert model.generate.call_count == 1


def test_original_user_message_is_saved_and_no_extra_memory_created(tmp_path):
    model = preview()
    model.generate = Mock(return_value=("可以吃番茄面。", "stop"))
    pet = Pet(Store(tmp_path / "chat.sqlite"), model_runner=model, verify_receipts=True)
    pet.store.exchange("晚饭吃什么", "可以考虑家常饭菜", "qwen")
    pet.chat("来点推荐")
    state = pet.store.state()
    assert state["messages"][-2]["content"] == "来点推荐"
    assert state["memories"] == []
    with pet.store.connect() as db: db.execute("DELETE FROM messages")
    model.generate.reset_mock()
    assert pet.chat("来点推荐")["reply"] == "你想要哪方面的推荐？"
    model.generate.assert_not_called()


def test_safety_and_execution_checks_run_before_short_followup_resolution():
    model = preview()
    model.generate = Mock(side_effect=AssertionError("must not generate"))
    controller = Mock()
    controller._safety.return_value = "请先离开危险区域。"
    controller.state.motion_state = "idle"
    assert model.reply([], "继续", controller) == "请先离开危险区域。"
    model.generate.assert_not_called()


def test_numeric_budget_update_is_scoped_and_normalized():
    from conversation_topic import amount_value, price_issue
    history = [("晚饭预算五十元，不吃辣。", "好的。")]
    frame, _ = resolve(history, "预算改成二十元，其余不变。")
    budget = frame.effective_budgets()["budget"]
    assert budget["amount_quote"] == "二十" and budget["source_turn"] == 2
    assert amount_value("二十") == amount_value("20") == 20
    assert price_issue(frame, "预算20元，可考虑番茄面，实际价格需要核对。") is None
    assert price_issue(frame, "推荐25元的鱼，所有选项都在20元内。")
    assert resolve(history, "推荐一本二十元的书")[0] is None


def test_frame_contains_no_assistant_facts_or_stale_topic_in_prompt():
    model = preview()
    model.generate = Mock(return_value=("可以选择蒸蛋配米饭。", "stop"))
    model.reply([("我想找天文学书籍", "可以看星图"), ("晚饭吃什么", "我已经订好了餐。")],
                "来点推荐", BehaviorController(), style="adult")
    prompt = model.generate.call_args.args[0]
    assert "天文学书籍" not in prompt[0]["content"]
    assert "晚饭吃什么" in prompt[0]["content"]
    assert "assistant_reference_only" in prompt[0]["content"]


def test_over_budget_unverified_price_never_reaches_chat(tmp_path):
    model = preview()
    model.generate = Mock(side_effect=[("一份蒸鱼25元，符合预算。", "stop"), ("可以选择番茄面，实际价格需核对。", "stop")])
    pet = Pet(Store(tmp_path / "budget.sqlite"), model_runner=model, verify_receipts=True)
    pet.store.exchange("晚饭预算二十元，不吃辣", "好", "qwen")
    result = pet.chat("来点推荐")
    assert "25元" not in result["reply"] and model.generate.call_count == 2
    assert "25元" not in str(pet.store.state()["messages"])
