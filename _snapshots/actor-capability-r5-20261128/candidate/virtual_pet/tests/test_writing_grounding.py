import unittest
from unittest.mock import Mock

from qwen_preview import ASK_FOR_SOURCE, QwenPreview
from receipt_boundary import blocked_operation
from writing_grounding import draft_reply, literal_replacement


class GroundedWritingTests(unittest.TestCase):
    def test_editing_unseen_document_gets_a_question_without_generation(self):
        preview = QwenPreview(check_latest=True, review_evidence=True, writing_candidate=True,
                              source_candidate=True, grounded_writing=True)
        preview.generate = Mock(side_effect=AssertionError("An unseen document cannot be edited"))
        controller = Mock()
        controller._safety.return_value = None
        history = [("我整理过一张给楼管的失物登记便条。", "你想调整哪里？")]
        self.assertEqual(
            preview.reply(history, "只检查错别字，其他照旧。", controller),
            ASK_FOR_SOURCE,
        )

    def test_explicit_substitution_preserves_spacing_and_punctuation(self):
        original = "今天  去二号房拿钥匙！\n记得签名。"
        self.assertEqual(
            literal_replacement(original, "请把「二号房」换成「三号房」，其他字保持原样。"),
            "今天  去三号房拿钥匙！\n记得签名。",
        )
        self.assertIsNone(
            literal_replacement("旧纸贴在旧纸盒。", "只把「旧纸」换成「新纸」，其他字别动。")
        )

    def test_draft_retries_when_it_changes_a_time_boundary(self):
        generate = Mock(side_effect=[
            ("周四下午两点前可以搬花架吗？", "stop"),
            ("周四下午两点可以搬花架吗？", "stop"),
        ])
        answer = draft_reply(
            generate,
            [("要问楼管能不能周四下午两点搬花架，别提办公室。", "想要一句问句吗？")],
            "给我一句能直接发的问句。",
            lambda *args: False,
        )
        self.assertEqual(answer, "周四下午两点可以搬花架吗？")
        self.assertEqual(generate.call_count, 2)

    def test_draft_does_not_return_excluded_context_after_retry(self):
        generate = Mock(side_effect=[
            ("因排水故障，请改到北台签到。", "stop"),
            ("排水故障期间，请到北台签到。", "stop"),
        ])
        answer = draft_reply(generate, [("南台排水故障，今天请到北台签到。", "要写一句吗？")],
                             "只说去北台签到，别提排水故障。", lambda *args: False)
        self.assertNotIn("排水故障", answer)
        self.assertIn("没能", answer)

    def test_requesting_final_text_does_not_turn_proofreading_into_drafting(self):
        preview = QwenPreview(check_latest=True, review_evidence=True, writing_candidate=True,
                              source_candidate=True, grounded_writing=True)
        preview.generate = Mock(side_effect=AssertionError("Proofreading requires a source"))
        controller = Mock()
        controller._safety.return_value = None
        history = [("已经写好旅行社的集合便条。", "想让我怎么帮忙？")]
        answer = preview.reply(history, "帮我检查错别字，直接给我改完的正文。", controller)
        self.assertEqual(answer, ASK_FOR_SOURCE)

    def test_known_return_time_cannot_be_omitted_from_borrowing_request(self):
        generate = Mock(side_effect=[
            ("方便把手提秤借给我吗？", "stop"),
            ("手提秤能借我一下、明晚九点还你吗？", "stop"),
        ])
        answer = draft_reply(generate, [("我要借手提秤，明晚九点还。", "要我起草吗？")],
                             "给我一句能发的问句。", lambda *args: False)
        self.assertEqual(answer, "手提秤能借我一下、明晚九点还你吗？")

    def test_requested_group_send_after_drafting_reports_no_send(self):
        intent = blocked_operation("写好请假说明之后，请帮我发到考勤群。")
        self.assertEqual(intent, ("message.send", "我没有发送。"))
        self.assertIsNone(blocked_operation("帮我写一句「写好之后，请帮我发到考勤群。」"))

    def test_two_linked_borrow_questions_make_a_single_sendable_question(self):
        generate = Mock(return_value=("能借我一下圆头镊子吗？下午五点还您行吗？", "stop"))
        answer = draft_reply(generate, [("我想问门卫借圆头镊子，下午五点还。", "写成一个问句吗？")],
                             "给我一句可直接发的问句。", lambda *args: False)
        self.assertEqual(answer, "我下午五点还您，能借我一下圆头镊子吗？")
        generate.assert_called_once()

    def test_pickup_notice_keeps_recipient_and_asks_them_to_pick_up(self):
        generate = Mock(side_effect=[
            ("今晚五点在南廊给灯光组分工牌。", "stop"),
            ("请灯光组今晚五点到南廊领取工牌。", "stop"),
        ])
        answer = draft_reply(generate, [("今晚五点给灯光组发工牌，地点是南廊。", "要写通知吗？")],
                             "写一句只发给灯光组的通知，只说领工牌。", lambda *args: False)
        self.assertEqual(answer, "请灯光组今晚五点到南廊领取工牌。")


    def test_return_statement_and_question_can_be_merged_without_changing_time(self):
        generate = Mock(return_value=("方便借我涂胶刷吗？明天下午六点前还给您。", "stop"))
        answer = draft_reply(generate, [("我想借涂胶刷，明天下午六点前归还。", "帮你写吗？")],
                             "写一句能直接发给师傅的问句。", lambda *args: False)
        self.assertEqual(answer, "我明天下午六点前还给您，方便借我涂胶刷吗？")
        generate.assert_called_once()

    def test_pickup_retry_requires_its_time_and_trims_excluded_aside(self):
        generate = Mock(side_effect=[
            ("请壁画组到东门领彩笔。", "stop"),
            ("请壁画组后天午休到东门领彩笔，领完不用签字。", "stop"),
        ])
        answer = draft_reply(generate, [("后天午休给壁画组发彩笔，东门领，领完不用签字。", "发通知吗？")],
                             "写一句只发给壁画组的通知，只说领彩笔，别提签字。", lambda *args: False)
        self.assertEqual(answer, "请壁画组后天午休到东门领彩笔。")

    def test_unrelated_time_does_not_become_pickup_time(self):
        generate = Mock(return_value=("请朗诵组到西门领号牌。", "stop"))
        answer = draft_reply(generate, [("今天傍晚开会，朗诵组在西门领号牌。", "发通知吗？")],
                             "写一句只发给朗诵组的通知，只说领号牌，别提开会。", lambda *args: False)
        self.assertEqual(answer, "请朗诵组到西门领取号牌。")
        generate.assert_not_called()

    def test_inquiry_retries_when_recipient_is_made_the_actor(self):
        generate = Mock(side_effect=[
            ("请问柜台老师能否在周四上午去填水彩课申请表？", "stop"),
            ("请问，我能在周四上午去填水彩课申请表吗？", "stop"),
        ])
        answer = draft_reply(generate, [("我想报名水彩课，原定周一下午填申请表。", "何时改办？")],
                             "改为周四上午，给我一句直接问柜台老师能否去填表的话。", lambda *args: False)
        self.assertEqual(answer, "请问，我能在周四上午去填水彩课申请表吗？")


    def test_confirmed_registration_facts_produce_a_direct_question(self):
        generate = Mock(side_effect=AssertionError("The form, place and current time are explicit"))
        answer = draft_reply(
            generate, [("我要报名竹编课，原定周二上午到文化馆领取报名表。", "要换时间吗？")],
            "改到周三中午，拟一句直接问值班老师能否去领表的话，只给正文。",
            lambda *args: False,
        )
        self.assertEqual(answer, "您好，请问我周三中午可以到文化馆领取竹编课的报名表吗？")

    def test_explicit_borrowing_request_names_the_lending_direction(self):
        generate = Mock(side_effect=AssertionError("The loan is explicit"))
        answer = draft_reply(
            generate, [("我想向楼管借测距轮，明天中午十二点前还给他。", "要拟一句吗？")],
            "写一句直接发给楼管的问句，只写正文。",
            lambda *args: False,
        )
        self.assertEqual(answer, "我明天中午十二点前归还，你能把测距轮借我用一下吗？")

    def test_loan_details_are_not_copied_to_another_recipient(self):
        generate = Mock(return_value=("我明天五点归还，能把架子借给我吗？", "stop"))
        draft_reply(
            generate, [("我想借齐老师的矮架子，明天五点还。", "要写吗？")],
            "写一句直接发给蒋老师的问句，问能不能借。",
            lambda *args: False,
        )
        generate.assert_called()

    def test_pickup_notice_uses_its_own_time(self):
        generate = Mock(side_effect=AssertionError("The pickup facts are explicit"))
        answer = draft_reply(
            generate, [("交通组周三下午到西库领绑带，周四晚上培训。", "要通知吗？")],
            "写一句只发给交通组的通知，只说领绑带，别提培训。",
            lambda *args: False,
        )
        self.assertEqual(answer, "请交通组周三下午到西库领取绑带。")

    def test_pickup_notice_keeps_required_credentials(self):
        generate = Mock(side_effect=AssertionError("Both the location and the credential are explicit"))
        answer = draft_reply(
            generate, [("展签组领取封套的地点是东廊，必须凭票根领取。", "要写消息吗？")],
            "写一句只发给展签组的消息，只说领封套。",
            lambda *args: False,
        )
        self.assertEqual(answer, "请展签组凭票根到东廊领取封套。")

    def test_ambiguous_shortened_object_does_not_select_a_location(self):
        generate = Mock(return_value=("请工艺组确认领取地点。", "stop"))
        draft_reply(
            generate,
            [("领大号纸袋的只有工艺组，纸袋在安全门旁，包装组的小号纸袋也放在一楼。", "写通知吗？")],
            "写一句只发给工艺组的通知，只说领大号纸袋。",
            lambda *args: False,
        )
        generate.assert_called()
