import unittest

from virtual_pet.fact_ledger_r26 import resolve
from virtual_pet.state_calculator_r26 import deterministic_reply


class FactLedgerR26Tests(unittest.TestCase):
    def test_material_list_declaration_and_natural_owners(self):
        history = [
            ("乐器课材料：节拍器、谱纸、铅笔、擦布。", "助手说法忽略。"),
            ("铅笔让家人准备，谱纸老师会发，擦布换成小毛巾。", ""),
        ]
        result = resolve(history, "我需要自己带什么？")
        self.assertEqual(result.route, "list")
        self.assertEqual(result.reply, "节拍器、小毛巾。")
        self.assertTrue(any(f.object == "铅笔" and f.owner == "家人" and f.excluded for f in result.facts))
        self.assertTrue(any(f.object == "谱纸" and f.owner == "老师" and f.excluded for f in result.facts))
        self.assertTrue(any(row["action"] == "replace" and row["new_value"] == "小毛巾" for row in result.audit))

    def test_initial_list_phrase_and_exclusion(self):
        history = [
            ("野餐清单是野餐垫、餐具、湿巾、遮阳帽。", ""),
            ("餐具由朋友带，遮阳帽不需要我带，湿巾改用纸巾。", ""),
        ]
        result = resolve(history, "只列我负责准备的物品。")
        self.assertEqual(result.route, "list")
        self.assertEqual(result.reply, "野餐垫、纸巾。")

    def test_take_exclusion_is_respected(self):
        history = [("郊游物品清单是坐垫、遮阳伞、纸巾。", ""),
                   ("遮阳伞不需要我拿。", "")]
        result = resolve(history, "列出我负责的物品。")
        self.assertEqual(result.reply, "坐垫、纸巾。")

    def test_negative_list_format_does_not_trigger_list_router(self):
        result = resolve([("今晚想看会儿历史。", "")], "只给我一个十分钟内的小动作，不要列清单。")
        self.assertEqual(result.route, "model")

    def test_chinese_amounts_and_units_scale_independently(self):
        history = [("四人份饮品要用柠檬汁两杯、蜂蜜十八克。", ""), ("改成两人份。", "")]
        result = resolve(history, "新用量是多少？")
        self.assertEqual(result.route, "ratio")
        self.assertEqual(result.reply, "柠檬汁1杯、蜂蜜9克。")
        self.assertEqual([f.unit for f in result.facts], ["份", "杯", "克"])

    def test_reported_status_preserves_source_time_and_unknown_current(self):
        history = [
            ("06:35园艺师说育苗灯没有亮。", "现在仍坏。"),
            ("07:10维修记录写着换了电源后试灯正常。", "已经彻底修好。"),
        ]
        result = resolve(history + [("08:00没收到新反馈。", "")], "最后有依据的情况是什么？")
        self.assertEqual(result.route, "reported_status")
        self.assertIn("07:10", result.reply)
        self.assertIn("维修记录", result.reply)
        self.assertIn("当前状态无法判断", result.reply)
        self.assertNotIn("当前已修复", result.reply)

    def test_inspection_record_wording_is_a_status_source(self):
        history = [("08:05检修单记载更换保险丝后试运行正常。", ""),
                   ("09:00没有收到后续报告。", "")]
        result = resolve(history, "最后能确认的依据是什么？")
        self.assertEqual(result.route, "reported_status")
        self.assertIn("08:05", result.reply)
        self.assertIn("检修单", result.reply)
        self.assertIn("当前状态无法判断", result.reply)

    def test_current_completion_question_cannot_overstate_old_status(self):
        history = [("09:40客服消息说订单正在核验，尚未出票。", "")]
        result = resolve(history, "10:30没有更新，订单现在完成出票了吗？")
        self.assertEqual(result.route, "reported_status")
        self.assertIn("当前状态无法判断", result.reply)
        self.assertIn("09:40", result.reply)

    def test_replacement_seed_does_not_inflate_unplanted_stock(self):
        history = [("花圃有8包种子，每包15粒。", ""), ("播下了26粒。", ""),
                   ("后来有4粒没发芽，换成新种子补上。", "")]
        result = deterministic_reply(history, "现有多少粒可用？")
        self.assertIn("94粒", result)
        self.assertIn("不另计为库存", result)
        self.assertNotIn("98粒", result)

    def test_stock_replacement_asks_about_unstated_counting_scope(self):
        history = [("仓库收到十二盒滤芯，每盒六个。", ""),
                   ("已经发出二十个，另外三个滤芯破损后用同规格新件替换。", "")]
        result = deterministic_reply(history, "未发出的合格滤芯库存还剩多少个？")
        self.assertIn("是否已包含在发出的20个中", result)
        self.assertIn("是否从这批库存扣除", result)

    def test_transit_time_reports_known_arrival_but_not_missing_legs(self):
        history = [("我17:18离开展馆，步行到地铁站要11分钟。", ""),
                   ("进站安检又用了4分钟。", "")]
        result = deterministic_reply(history, "17:50的预约能赶上吗？")
        self.assertIn("17:33", result)
        self.assertIn("17分钟", result)
        self.assertIn("无法判断能否赶上", result)
        self.assertIn("缺少后续交通", result)


if __name__ == "__main__":
    unittest.main()
