import unittest
from virtual_pet.state_calculator import deterministic_reply


class StateCalculatorR23Tests(unittest.TestCase):
    def test_cumulative_stock_uses_user_turns(self):
        history = [("温室原有9盘幼苗，每盘11株。", "温室共有99株。"),
                   ("先移栽23株。", "还剩76株。")]
        self.assertEqual(deterministic_reply(history, "其中7株后来退回。现在还剩多少株？"),
                         "现在还剩83株。")

    def test_container_inventory_with_invalid_and_replenished_boxes(self):
        history = [("每盒有16支笔，收到9盒。", "共144支。"),
                   ("清点发现1盒是空盒。", "有8盒可用。")]
        self.assertEqual(deterministic_reply(history, "后来补到3盒完整的。现在有多少支可用？"),
                         "现在有176支可用。")

    def test_corrected_reading_progress(self):
        history = [("手册共310页，我读到第64页。", "已读到64页。"),
                   ("更正，实际只读到第54页。", "已按54页计算。")]
        self.assertEqual(deterministic_reply(history, "随后又读了36页，还剩多少页？"), "还剩220页。")

    def test_duration_recomputes_after_break_update(self):
        history = [("活动从09:48开始，三段展示各26分钟，中间两次休息各8分钟。", "总时长116分钟。"),
                   ("两次休息都改成3分钟，展示时长不变。", "按新条件重新计算。")]
        self.assertEqual(deterministic_reply(history, "新的结束时间是什么？"), "结束时间是11:12。")

    def test_date_and_month_rollover(self):
        history = [("渡轮原定4月30日23:35出港，航程约32分钟。", "预计5月1日00:07到港。"),
                   ("现在通知推迟50分钟。", "正在更新。")]
        self.assertEqual(deterministic_reply(history, "请给出新的离港和靠岸时间。"),
                         "更新后预计5月1日00:25出发，约5月1日00:57到达。")

    def test_ratio_scaling(self):
        history = [("五人份要用燕麦350克、葡萄干125克。", "已记下原比例。"),
                   ("改成三人份，比例不变。", "按三人份换算。")]
        self.assertEqual(deterministic_reply(history, "只报两种材料用量。"), "燕麦210克、葡萄干75克。")

    def test_fee_exemption_and_separate_room_charge(self):
        history = [("材料费每人31元，先按7人估算。", "217元。"),
                   ("实际5人参加，其中1人自带材料免材料费。", "按4人收材料费。")]
        self.assertEqual(deterministic_reply(history, "另收教室费44元，一共多少元？"),
                         "总费用是168元。")

    def test_missing_last_leg_is_explicit_unknown(self):
        history = [("我7:42出门，走到车站需要16分钟。", "预计7:58到车站。"),
                   ("安检又用了5分钟。", "预计8:03完成安检。")]
        answer = deterministic_reply(history, "8:18的面试能赶上吗？还剩多少时间？")
        self.assertIn("无法判断能否按时到达", answer)
        self.assertIn("车站到面试地点", answer)

    def test_latest_status_from_user_evidence_only(self):
        history = [("07:40前台说大厅打印机故障。", "打印机仍然故障。"),
                   ("08:25维修员说故障已修好并试打正常。", "现在打印机正常。")]
        answer = deterministic_reply(history, "09:10没有新消息，最后确认的状态是什么？")
        self.assertIn("08:25", answer)
        self.assertIn("无法据此确认现在的实时状态", answer)
        self.assertNotIn("卡纸。", answer.split("最后一次明确报告")[-1])

    def test_ambiguous_and_negative_inputs_are_not_intercepted(self):
        self.assertIsNone(deterministic_reply([], "我觉得大概有二十多箱，应该还剩不少吧？"))
        self.assertIsNone(deterministic_reply([], "活动从25:90开始，三段活动各20分钟，几点结束？"))


if __name__ == "__main__":
    unittest.main()
