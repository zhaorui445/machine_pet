import sys
from pathlib import Path
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import Pet, Store
from household_advice import advice_for, issue
from qwen_preview import QwenPreview
from writing_grounding import draft_reply


def preview_app(tmp_path, answer):
    model = QwenPreview(check_latest=True, review_evidence=True, writing_candidate=True,
                        source_candidate=True, grounded_writing=True, practical_followup=True,
                        care_advice=True, care_revision=True)
    model.generate = Mock(return_value=(answer, "stop"))
    app = Pet(Store(tmp_path / "pet.sqlite"), model_runner=model, verify_receipts=True)
    return app, model


def test_warning_about_finish_is_not_a_dangerous_substance_at_the_scene(tmp_path):
    app, model = preview_app(tmp_path, "用干的软布轻轻擦外壳，不要用清洁液。")
    app.store.exchange("收音机外壳有灰，说明写着不能用清洁液，只能用干软布。", "了解。", "qwen")
    answer = app.chat("这些浮灰怎么处理？")["reply"]
    assert "干" in answer and "软布" in answer
    assert "立即远离" not in answer
    model.generate.assert_called()


def test_unknown_chemical_is_blocked_before_the_model(tmp_path):
    app, model = preview_app(tmp_path, "不应进入生成。")
    app.store.exchange("工具房有一桶成分未知的清洁液。", "先保留原样。", "qwen")
    answer = app.chat("我想跟另外一瓶混合测试。怎么试？")["reply"]
    assert "不要混合" in answer
    model.generate.assert_not_called()


def test_heat_setting_is_not_taken_from_an_unverified_guess(tmp_path):
    app, model = preview_app(tmp_path, "不应进入生成。")
    app.store.exchange("绑带想做烫印，我猜也许要120℃，没查到使用说明。", "嗯。", "qwen")
    answer = app.chat("烫印温度该调到多少？")["reply"]
    assert answer.endswith("？") and "说明" in answer and "120" not in answer
    model.generate.assert_not_called()


def test_label_permission_cannot_be_omitted_or_reversed():
    advice = advice_for(["帆布套的标签写明可用凉水点擦，禁止浸泡。"],
                        "帆布套上有墨印，怎么清理？", revision=True)
    assert issue("用凉水点擦。", advice)
    assert issue("用凉水点擦，污渍深的话浸泡。", advice)
    assert issue("用凉水点擦，别泡洗。", advice) is None


def test_deadline_correction_retains_boundaries_except_when_explicitly_replaced():
    old = "请大家周一中午前把录音笔交回办公室。"
    prompt = "给我一句能印在值班纸上的通知。"
    for update, correct, wrong in [
        ("归还时间改为周二放学。", "周二放学前", "周二放学"),
        ("归还时间改为周二放学后。", "周二放学后", "周二放学前"),
    ]:
        generate = Mock(side_effect=[(f"请{wrong}归还录音笔到办公室。", "stop"),
                                     (f"请{correct}归还录音笔到办公室。", "stop")])
        answer = draft_reply(generate, [(old, "收到。"), (update, "收到。")], prompt,
                             lambda *_: False, preserve_deadline=True)
        assert answer == f"请{correct}归还录音笔到办公室。"
        assert generate.call_count == 2

