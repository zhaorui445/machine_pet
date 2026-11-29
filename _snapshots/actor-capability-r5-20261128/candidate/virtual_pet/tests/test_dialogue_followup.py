import json
import sys
import tempfile
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import Pet, Store
from dialogue_followup import resolve_offer_confirmation
from qwen_preview import QwenPreview, requires_evidence_review


def test_affirmative_resolves_only_a_clear_assistant_offer():
    history = [("晚饭吃什么？", "可以试试炒青菜配豆腐，或者一碗热汤面，搭配一份小菜。需要具体推荐吗？")]
    assert resolve_offer_confirmation(history, "需要") != "需要"
    assert resolve_offer_confirmation(history, "不需要") == "不需要"
    assert resolve_offer_confirmation([("你好", "你好呀。")], "需要") == "需要"


def test_pet_passes_resolved_request_and_context_to_model_but_logs_user_text():
    with tempfile.TemporaryDirectory() as temp:
        runner = QwenPreview(current_question=True)
        pet = Pet(Store(Path(temp) / "pet.sqlite3"), model_runner=runner)
        pet.store.exchange("晚饭吃什么？", "可以试试炒青菜配豆腐，或者一碗热汤面，搭配一份小菜。需要具体推荐吗？", "qwen")
        response = {"choices": [{"message": {"content": "那就选热汤面配一份小菜，简单又暖和。"}, "finish_reason": "stop"}]}
        with patch.object(runner.opener, "open", return_value=BytesIO(json.dumps(response).encode("utf-8"))) as opened:
            result = pet.chat("需要")
        payload = json.loads(opened.call_args.args[0].data)
        assert "直接给出你所说的具体内容" in payload["messages"][-1]["content"]
        assert "不要要求用户重复问题" in payload["messages"][-1]["content"]
        system = payload["messages"][0]["content"]
        assert "需要具体推荐吗" in system
        assert result["reply"] == "那就选热汤面配一份小菜，简单又暖和。"
        rows = pet.store.state()["messages"]
        assert rows[-2]["content"] == "需要"


def test_new_standalone_request_skips_the_extra_evidence_generation_call():
    runner = QwenPreview(review_evidence=True, current_question=True)
    answer = ("可以煮番茄蛋汤，做法简单。", "stop")
    with patch.object(runner, "generate", return_value=answer) as generate:
        reply = runner.reply([("之前在聊整理书桌。", "可以先按常用程度分类。")],
                             "晚饭做什么汤简单？", type("Controller", (), {"_safety": lambda *_: None})())
    assert reply == answer[0]
    assert generate.call_count == 1


def test_cross_turn_reference_keeps_the_evidence_review_call():
    runner = QwenPreview(review_evidence=True, current_question=True)
    with patch.object(runner, "generate", side_effect=[('{"relevant":true}', "stop"), ("那它先放在靠门的架子上。", "stop")]) as generate:
        reply = runner.reply([("盒子暂时不能放窗台。", "可以先放在靠门的架子上。")],
                             "那它现在放哪里？", type("Controller", (), {"_safety": lambda *_: None})())
    assert reply == "那它先放在靠门的架子上。"
    assert generate.call_count == 2


def test_generic_continuation_words_do_not_trigger_an_extra_generation_call():
    history = [("昨天聊了收纳", "可以按类别整理。")]
    for user in ("继续介绍厨房收纳方法。", "分别介绍几种常见汤。", "还有哪些适合初学者的科学书？"):
        assert not requires_evidence_review([history[0][0]], user)


def test_explicit_references_and_constraint_updates_keep_evidence_review():
    history = [("盒子暂时不能放窗台。", "可以先放在靠门的架子上。")]
    for user in ("那它现在放哪里？", "按刚才说的架子安排。", "改成放进柜子里。"):
        assert requires_evidence_review([history[0][0]], user)


def test_default_reply_token_budget_is_lower_but_detail_requests_get_more_room():
    runner = QwenPreview(current_question=True)
    controller = type("Controller", (), {"_safety": lambda *_: None})()
    with patch.object(runner, "generate", return_value=("可以。", "stop")) as generate:
        runner.reply([], "你好", controller)
    payload = json.loads(generate.call_args.args[0] and "{}") if False else None
    assert runner.response_token_limit == 128
    with patch.object(runner, "generate", return_value=("第一步……", "stop")):
        runner.reply([], "请详细列出完整步骤。", controller)
    assert runner.response_token_limit == 256
    with patch.object(runner, "generate", return_value=("第一题……", "stop")):
        runner.reply([], "给我出几道题。", controller)
    assert runner.response_token_limit == 256
