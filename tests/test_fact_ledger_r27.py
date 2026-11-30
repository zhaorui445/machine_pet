import unittest

from virtual_pet.fact_ledger_r27 import resolve
from virtual_pet.state_calculator_r27 import deterministic_reply


class FactLedgerR27Tests(unittest.TestCase):
    def test_ratio_tracks_new_container_unit_and_previous_recipe(self):
        history = [("七壶桂花茶要用桂花14克、热水1.4升。", "助手曾重复过配方。"),
                   ("这次只泡四壶。", "")]
        result = resolve(history, "新用量是多少？")
        self.assertEqual(result.route, "ratio")
        self.assertEqual(result.reply, "桂花8克、热水0.8升。")
        self.assertIn("升", result.reply)

    def test_ambiguous_inventory_replacement_fails_closed(self):
        history = [("工坊入库九箱陶瓷杯，每箱十二只。", ""),
                   ("已经领走二十只，另有两只破损后换了同款新杯。", "")]
        answer = deterministic_reply(history, "完好库存还剩多少只？")
        self.assertIn("是否计入已发出数量", answer)
        self.assertIn("替换件从哪个库存来源扣除", answer)

    def test_roll_count_and_total_length_are_calculated_from_user_facts(self):
        history = [("储物间有五卷绳子，每卷长度18米。", ""),
                   ("活动布置用掉两卷。", "")]
        answer = deterministic_reply(history, "还剩几卷、总长多少米？")
        self.assertEqual(answer, "还剩3卷，总长54米。")

    def test_known_route_time_does_not_claim_arrival_at_destination(self):
        history = [("我15:24从植物园东门出发，走到停车场要9分钟。", ""),
                   ("找车又花了6分钟。", "")]
        answer = deterministic_reply(history, "15:55的接驳车能赶上吗？")
        self.assertIn("15:39", answer)
        self.assertIn("16分钟", answer)
        self.assertIn("无法判断能否赶上", answer)

    def test_status_source_time_is_not_extended_to_the_present(self):
        history = [("08:40校务平台显示宿舍申请仍在复核。", ""),
                   ("09:30没有新通知。", "")]
        result = resolve(history, "10:00申请现在通过了吗？")
        self.assertEqual(result.route, "reported_status")
        self.assertIn("08:40", result.reply)
        self.assertIn("校务平台", result.reply)
        self.assertIn("当前状态无法确认", result.reply)
        self.assertNotIn("当前仍在复核", result.reply)


if __name__ == "__main__":
    unittest.main()
