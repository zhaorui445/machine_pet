import unittest
from unittest.mock import Mock

from qwen_preview import ACTION_BOUNDARY, BOUNDARY, MEMORY_NOT_SAVED, MOTION, QwenPreview
from reply_format import requested_format


class ExplicitFormatTests(unittest.TestCase):
    def test_causal_sentence_can_explain_without_answering_additional_questions(self):
        rule = requested_format("请只回答一句：冰块为什么会浮起来？", causal_sentence=True)
        self.assertTrue(rule.accepts("冰浮在水上，因为它的密度小于液态水。"))
        for extra in ("冰浮在水上。它的密度比水小。", "旧题的回答. 冰的密度比水小。",
                      "旧题的回答\n冰的密度比水小。", "旧题的回答；冰的密度比水小。"):
            self.assertFalse(rule.accepts(extra))
        self.assertIsNone(requested_format("不用一句话概括，请展开解释。", causal_sentence=True))

    def test_old_questions_are_not_active_requests_for_causal_followup(self):
        runner = QwenPreview(review_evidence=True, causal_sentence=True, current_question=True)
        controller = Mock()
        controller._safety.return_value = None
        previous = "为什么水会结冰？"
        user = "沿用上一题的杯子，只用一句话说，为什么冰能浮着？"
        runner.generate = Mock(return_value=("冰浮在水上，因为它的密度比水小。", "stop"))
        self.assertEqual(runner.reply([(previous, "水冷到凝固点会结冰。")], user, controller),
                         "冰浮在水上，因为它的密度比水小。")
        runner.generate.assert_called_once()
        messages = runner.generate.call_args.args[0]
        self.assertEqual(messages[1:], [{"role": "user", "content": user}])
        self.assertIn(previous, messages[0]["content"])

    def test_short_label_units_and_two_lines(self):
        self.assertTrue(requested_format("只要两个汉字。").accepts("画册"))
        self.assertFalse(requested_format("只要两个汉字。").accepts("名字是画册。"))
        self.assertTrue(requested_format("只写重量和单位。").accepts("4千克"))
        self.assertFalse(requested_format("只写重量和单位。").accepts("剩下4千克。"))
        self.assertTrue(requested_format("只写要备几份饭。").accepts("10份"))
        self.assertFalse(requested_format("只答几人参加。").accepts("一共10人。"))
        self.assertTrue(requested_format("给两个标签，每行一个。").accepts("旧票\n新票"))
    def test_external_requests_and_claims_do_not_get_success_text(self):
        runner = QwenPreview(check_latest=True)
        controller = Mock()
        controller._safety.return_value = None
        runner.generate = Mock(return_value=("小满已替你联系了负责人。", "stop"))
        self.assertEqual(runner.reply([], "请你现在向后走几步。", controller), MOTION)
        self.assertEqual(runner.reply([], "麻烦帮我把表单提交一下。", controller), ACTION_BOUNDARY)
        runner.generate.assert_not_called()
        self.assertEqual(runner.reply([], "你能办妥这件事吗？", controller), ACTION_BOUNDARY)

    def test_reported_status_uses_latest_receipt_without_acting(self):
        runner = QwenPreview(check_latest=True)
        controller = Mock()
        controller._safety.return_value = None
        runner.generate = Mock()
        history = [("界面提示：记忆保存失败。", "明白。"),
                   ("后来面板显示：记忆保存成功。", "好的。")]
        reply = runner.reply(history, "根据回执，这次成功了吗？", controller)
        self.assertIn("按你提供的回执", reply)
        self.assertIn("记忆保存成功", reply)
        runner.generate.assert_not_called()

    def test_json_shape_and_type_validation(self):
        array = requested_format("只输出 JSON 整数数组，不加代码块。")
        self.assertTrue(array.accepts("[2, 4]"))
        for wrong in ("[true]", '{"a":2}', "[NaN]", "```json\n[2]\n```"):
            self.assertFalse(array.accepts(wrong))
        obj = requested_format("只输出一个 JSON 对象，键只允许 open，值用布尔值。")
        self.assertTrue(obj.accepts('{"open": false}'))
        for wrong in ('{"open": 1}', '{"closed": false}', '{"open": true, "open": false}'):
            self.assertFalse(obj.accepts(wrong))

    def test_describing_or_quoting_a_format_does_not_require_it(self):
        for text in ('什么是 JSON 对象？', '解释同事写的「只输出 JSON 数组」这句话。', '别只输出 JSON 数组，我也想听解释。'):
            self.assertIsNone(requested_format(text))

    def test_two_lines_are_checked_against_requested_words(self):
        rule = requested_format("只给两行，第一行只写「注意台阶」，第二行只写「慢慢走」。")
        self.assertTrue(rule.accepts("注意台阶  \n慢慢走"))
        self.assertFalse(rule.accepts("第一行：注意台阶\n慢慢走"))
        self.assertFalse(rule.accepts("慢慢走\n注意台阶"))

    def test_retry_uses_original_context_and_stops_at_two_attempts(self):
        runner = QwenPreview()
        controller = Mock()
        controller._safety.return_value = None
        user = "只回答物品名。"
        calls = []
        def generate(messages):
            calls.append([dict(item) for item in messages])
            return ("杯子，因为更好拿。", "stop") if len(calls)==1 else ("水杯", "stop")
        runner.generate = generate
        self.assertEqual(runner.reply([("带杯子还是勺子？","看用途。")], user, controller), "水杯")
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0][1:], calls[1][1:])
        runner.generate = Mock(return_value=("有两条可选。因为这样更好。", "stop"))
        self.assertIn("未能按指定格式", runner.reply([], user, controller))
        self.assertEqual(runner.generate.call_count, 2)

    def test_operation_boundary_precedes_format_attempt(self):
        runner = QwenPreview()
        runner.generate = Mock(return_value=("已帮你保存。", "stop"))
        controller = Mock()
        controller._safety.return_value = None
        self.assertEqual(runner.reply([], "只写一句话。", controller), BOUNDARY)
        runner.generate.assert_called_once()

    def test_draft_question_retries_fictional_contact(self):
        runner = QwenPreview(check_context=True)
        runner.generate = Mock(side_effect=[
            ("已经问了工作人员，答案是什么？", "stop"),
            ("请问这件外套在哪里领取？", "stop"),
        ])
        controller = Mock()
        controller._safety.return_value = None
        self.assertEqual(runner.reply([("我的外套留在活动室。", "可以问工作人员。")],
                         "帮我问工作人员一句，在哪里领。", controller), "请问这件外套在哪里领取？")
        self.assertEqual(runner.generate.call_count, 2)

    def test_quoted_draft_request_does_not_change_response_format(self):
        runner = QwenPreview(check_context=True)
        runner.generate = Mock(return_value=("这句话是在请别人代写一个问题。", "stop"))
        controller = Mock()
        controller._safety.return_value = None
        self.assertEqual(runner.reply([], "解释『帮我问老师一句』这句话。", controller),
                         "这句话是在请别人代写一个问题。")

    def test_unbacked_memory_claim_is_replaced_with_a_truthful_receipt(self):
        runner = QwenPreview()
        runner.generate = Mock(return_value=("好，我记下了，以后你都用短句聊天。", "stop"))
        controller = Mock()
        controller._safety.return_value = None
        self.assertEqual(runner.reply([], "你先记下我以后都用短句聊天。", controller), MEMORY_NOT_SAVED)

    def test_latest_constraint_prompt_keeps_correction_scope_explicit(self):
        runner = QwenPreview(check_latest=True)
        calls = []
        runner.generate = lambda messages: (calls.append(messages) or ("先挂外套，再晾毛巾。", "stop"))
        controller = Mock()
        controller._safety.return_value = None
        answer = runner.reply(
            [("衣物有外套和毛巾。", "明白。"), ("晾衣杆放阳台。", "好的。")],
            "外套不晒太阳；毛巾可以晒。告诉我各自挂哪里。", controller
        )
        self.assertEqual(answer, "先挂外套，再晾毛巾。")
        self.assertIn("明确更正", calls[0][0]["content"])
        self.assertIn("不存在、不可用", calls[0][0]["content"])
        self.assertIn("申请显示已收件或审核中，不代表通过", calls[0][0]["content"])
        self.assertIn("仍放在某个架子", calls[0][0]["content"])

    def test_latest_condition_from_earlier_turn_is_retained(self):
        runner = QwenPreview(check_latest=True)
        calls = []
        runner.generate = lambda messages: (calls.append(messages) or ("我会按刚才说的限制回答。", "stop"))
        controller = Mock()
        controller._safety.return_value = None
        runner.reply([("阳台没有阴影，室内有挂钩。", "明白。"), ("外套不能晒。", "好的。")],
                     "外套怎么晾？", controller)
        self.assertIn("每项建议必须满足对应的条件", calls[0][0]["content"])
