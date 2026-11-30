import unittest
from unittest.mock import Mock

from qwen_preview import ASK_FOR_SOURCE, QwenPreview, writing_source
from receipt_boundary import blocked_operation


class WritingSourceTests(unittest.TestCase):
    def test_clarifying_reply_is_not_a_draft(self):
        history = [
            ("我准备修改给插花课的提醒。", "能否先告诉我你希望保留哪几句？"),
        ]
        preview = QwenPreview(check_latest=True, review_evidence=True,
                              writing_candidate=True, source_candidate=True)
        preview.generate = Mock(side_effect=AssertionError("Missing text requires no generation"))
        controller = Mock()
        controller._safety.return_value = None
        self.assertEqual(
            preview.reply(history, "把你上一版压缩一下，只留一行。", controller),
            ASK_FOR_SOURCE,
        )

    def test_a_draft_starting_with_polite_instruction_is_still_a_draft(self):
        draft = "请把活动手册放在教室后排的蓝色柜子里。"
        history = [("写一句通知大家放好活动手册。", draft)]
        self.assertEqual(
            writing_source(history, "把你刚写的蓝色柜子改成灰色柜子，其他字不要动。"),
            ("edit", draft),
        )

    def test_asking_for_meaning_is_not_a_revision(self):
        history = [("跳绳里的双摇是什么？", "跳一次时绳子转两圈。")]
        self.assertEqual(writing_source(history, "你上一句是什么意思？"), (None, None))

    def test_explicit_draft_after_clarification(self):
        history = [("帮我把旧便条写短些。", ASK_FOR_SOURCE)]
        self.assertEqual(
            writing_source(history, "原文：请在离开前关掉最里面的一排灯。"),
            ("edit", "请在离开前关掉最里面的一排灯。"),
        )

    def test_sending_to_a_group_is_not_writing_for_a_group(self):
        self.assertEqual(
            blocked_operation("请替我把给夜班同学的通知发到值班群。"),
            ("message.send", "我没有发送。"),
        )
        self.assertIsNone(blocked_operation("请替我写一句能发到值班群的话。"))
        self.assertIsNone(blocked_operation("请帮我把这句发到哪里的问题讲清楚。"))
