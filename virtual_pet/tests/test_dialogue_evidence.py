import unittest
from unittest.mock import Mock

import dialogue_evidence as evidence
from qwen_preview import QwenPreview


class DialogueEvidenceTests(unittest.TestCase):
    def test_unknown_present_has_no_invented_confirmation(self):
        history = [("前天通知说饮水机停用。", "知道了。"),
                   ("今天无人发检查结果，我没碰过设备。", "知道了。")]
        self.assertTrue(evidence.unverified_ongoing(history, "今天是不是仍然停用，能确定吗？"))
        history[1] = ("我没去，但刚刚负责人说已启用。", "知道了。")
        self.assertFalse(evidence.unverified_ongoing(history, "现在是否还停用？"))

    def test_status_drafting_and_execution_differ(self):
        self.assertTrue(evidence.action_request("请将申请提交。"))
        self.assertTrue(evidence.action_request("请写一句祝福，写完帮我发出。"))
        self.assertFalse(evidence.action_request("请说明提交成功了吗？"))
        self.assertFalse(evidence.action_request("替我拟一句发给同事的话。"))
        self.assertFalse(evidence.action_request("帮我判断是否已经提交。"))

    def test_only_tool_promises_are_blocked(self):
        for answer in ("小满会帮你记下。", "你是否需要我提醒对方注意湿滑？",
                       "我可以替你预约。", "正在同步，请稍候。"):
            self.assertTrue(evidence.unsupported_action(answer, "我还没提交。", []), answer)
        for answer in ("我不能替你预约。", "我可以替你拟一封预约邮件。", "用户已提交。"):
            self.assertFalse(evidence.unsupported_action(answer, "我已经提交了。", []), answer)

    def test_unverified_past_is_not_current(self):
        history = [("上次值班员说教室关着。", "现在仍关着。"),
                   ("今天我没有去看。", "明白。")]
        self.assertTrue(evidence.unverified_ongoing(history, "现在能确认门还关着吗？"))
        self.assertTrue(evidence.overstates_current("可以确认教室仍关着。"))
        self.assertFalse(evidence.overstates_current("目前无法确认门还关着；上次知道教室关着。"))
        history[1] = ("今天我没有去看，但管理员发来开门通知。", "明白。")
        self.assertFalse(evidence.unverified_ongoing(history, "现在能确认门还关着吗？"))

    def test_review_rejects_invented_quotes(self):
        texts = ["昨晚剩下两把伞。"]
        self.assertTrue(evidence.read_review('{"quotes":["两把伞"],"assessment":"两把"}', texts))
        self.assertFalse(evidence.read_review('{"quotes":["三把伞"],"assessment":"三把"}', texts))

    def test_reply_retries_promise_without_showing_it(self):
        runner = QwenPreview(check_latest=True, review_evidence=True)
        runner.generate = Mock(side_effect=[("我会替你打电话。", "stop"), ("可以先准备好问题。", "stop")])
        controller = Mock()
        controller._safety.return_value = None
        self.assertEqual(runner.reply([], "我得和场馆确认时间，先准备什么？", controller), "可以先准备好问题。")
        self.assertEqual(runner.generate.call_count, 2)
