import unittest
from virtual_pet.state_ledger_r24 import build_ledger, structured_reply


class StateLedgerR24Tests(unittest.TestCase):
    def test_only_updates_the_named_schedule_item(self):
        history = [("周四09:50参加木工课，14:20去取相机。", "原安排已整理。"),
                   ("木工课推迟35分钟，取相机时间不变。", "木工课改到10:25。")]
        self.assertEqual(structured_reply(history, "列出两项新安排。"),
                         "周四 10:25参加木工课；周四 14:20去取相机。")

    def test_explicit_target_item_can_be_replaced_by_new_time(self):
        history = [("周一08:40参加合唱排练，16:10去领包裹。", "已记录。"),
                   ("第2项改到16:35，排练照旧。", "已更新包裹时间。")]
        self.assertEqual(structured_reply(history, "请列出两项时间。"),
                         "周一 08:40参加合唱排练；周一 16:35去领包裹。")

    def test_list_replacement_exclusion_and_original_order(self):
        history = [("写生要带画板、遮阳帽、纸巾和水壶。", "清单已列出。"),
                   ("遮阳帽由同伴准备，纸巾换成湿巾。", "已更新清单。")]
        self.assertEqual(structured_reply(history, "按原顺序只列我自己要带的东西。"),
                         "画板、湿巾、水壶。")

    def test_ambiguous_target_fails_closed(self):
        history = [("周一08:40参加合唱排练，16:10去领包裹。", "已记录。"),
                   ("第一项改到10:00，包裹安排也提前。", "两项都更新。")]
        self.assertIsNone(structured_reply(history, "列出两项新安排。"))

    def test_ledger_never_uses_assistant_text_as_fact(self):
        history = [("周四09:50参加木工课，14:20去取相机。", "改到了12:00。")]
        facts = build_ledger(history, "木工课提前10分钟，列出两项时间。")
        self.assertEqual([fact.source for fact in facts], [
            "周四09:50参加木工课，14:20去取相机。",
            "木工课提前10分钟，列出两项时间。"])
        self.assertEqual(structured_reply(history, "木工课提前10分钟，列出两项时间。"),
                         "周四 09:40参加木工课；周四 14:20去取相机。")

    def test_status_answer_preserves_user_evidence_and_timestamp(self):
        history = [("08:05工坊记录说激光打印机无显示。", "打印机仍无显示。"),
                   ("08:40技师消息说换电池后读数恢复正常。", "现在读数正常。")]
        answer = structured_reply(history, "09:20没有新消息，最后确认的状态是什么？")
        self.assertIn("08:40", answer)
        self.assertIn("用户提供的记录", answer)
        self.assertIn("无法判断此刻的实时状态", answer)
        self.assertNotIn("仍无显示。", answer.split("最后一次用户提供的记录")[-1])

    def test_unknown_route_does_not_claim_arrival_at_movie(self):
        history = [("我15:18从码头出发，走到公交站要11分钟。", "约15:29到站。"),
                   ("等候上车又花了4分钟。", "约15:33上车。")]
        answer = structured_reply(history, "15:55的电影能赶上吗？")
        self.assertIn("15:29", answer)
        self.assertIn("无法判断能否赶上", answer)
        self.assertIn("公交行驶", answer)


if __name__ == "__main__":
    unittest.main()
