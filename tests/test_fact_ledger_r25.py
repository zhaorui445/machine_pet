import unittest
from virtual_pet.fact_ledger_r25 import active_turns, resolve


class FactLedgerR25Tests(unittest.TestCase):
    def test_owner_variants_replacement_exclusion_and_audit(self):
        history = [("露营要带滤水瓶、谱夹、能量棒和纸巾。", "错误摘要：都由用户准备。"),
                   ("老师会发谱夹，朋友带能量棒。", "旧助手的归属说法不作事实。"),
                   ("纸巾改用湿巾，滤水瓶由家人准备。", "清单已更新。")]
        result = resolve(history, "只需要我带哪些东西？")
        self.assertEqual(result.reply, "湿巾。")
        self.assertEqual(result.route, "list")
        self.assertTrue(any(row["action"] == "assign_owner" and row["owner"] == "老师" for row in result.audit))
        self.assertTrue(any(row["action"] == "replace" and row["old_value"] == "纸巾" and row["new_value"] == "湿巾" for row in result.audit))
        self.assertTrue(all("错误摘要" not in row.get("user_text", "") for row in result.audit))

    def test_fraction_words_units_and_exact_scaling(self):
        history = [("七份浓汤需要燕麦350克、豆粉140克。", "不要参考助手总结。"),
                   ("改做四份，比例不变。", "已缩放。")]
        result = resolve(history, "只报材料用量和单位。")
        self.assertEqual(result.reply, "燕麦200克、豆粉80克。")
        self.assertEqual(result.route, "ratio")
        self.assertTrue(all(item["unit"] == "克" for item in result.audit if item["action"] == "scale"))

    def test_unknown_material_unit_fails_closed(self):
        history = [("六份饮料配方需要果汁3杯、糖12克。", "算好了。"),
                   ("做三份。", "剂量已调整。")]
        result = resolve(history, "新的用量是多少？")
        self.assertEqual(result.route, "clarification")
        self.assertIn("单位", result.reply)

    def test_schedule_change_keeps_other_event_and_provenance(self):
        history = [("星期五09:25参加陶艺体验，14:45去领相框。", "上一轮助手时间有误，应忽略。"),
                   ("陶艺体验提前35分钟，相框领取时间不动。", "已更新安排。")]
        result = resolve(history, "按新时间列出所有安排。")
        self.assertEqual(result.reply, "星期五 08:50参加陶艺体验；星期五 14:45去领相框。")
        self.assertTrue(any(item["action"] == "retained" and item["object"] == "去领相框" for item in result.audit))

    def test_ambiguous_schedule_requires_clarification(self):
        history = [("周一08:30参加陶艺体验，15:10去取相框。", "记录好了。"),
                   ("第一项提前，第二项也推迟。", "两个时间都改变了。")]
        result = resolve(history, "列出更新后的两项时间。")
        self.assertEqual(result.route, "clarification")
        self.assertIn("缺少", result.reply)

    def test_status_cites_user_report_and_time(self):
        history = [("昨天上午，前台说大厅打印机卡纸。", "当前仍卡纸。"),
                   ("今日09:18工作人员报告说清理后试印成功。", "现在打印正常。")]
        result = resolve(history, "10:00没有新消息，最后确认的状态是什么？")
        self.assertEqual(result.route, "reported_status")
        self.assertIn("09:18", result.reply)
        self.assertIn("工作人员", result.reply)
        self.assertIn("不是实时核验", result.reply)

    def test_unknown_journey_identifies_missing_final_leg(self):
        history = [("我16:14离开展馆，步行到公交站要13分钟。", "到站时间16:27。"),
                   ("候车又花了5分钟。", "大约16:32上车。")]
        result = resolve(history, "16:55的演出赶得上吗？")
        self.assertEqual(result.route, "journey_unknown")
        self.assertIn("最终目的地", result.reply)
        self.assertIn("无法判断", result.reply)

    def test_topic_switch_resets_old_facts(self):
        history = [("原计划带相机、三脚架和雨衣。", "都已放进包里。"),
                   ("换个话题，周日12:10参加合唱排练，16:00去买花。", "旧清单结束。"),
                   ("排练提前20分钟，买花时间不变。", "我会照办。")]
        result = resolve(history, "列出最新两项安排。")
        self.assertEqual(result.reply, "周日 11:50参加合唱排练；周日 16:00去买花。")
        self.assertNotIn("三脚架", str(result.audit))

    def test_model_fallback_history_is_pruned_after_topic_switch(self):
        history = [("清单：相机、脚架和雨披。", "都由你带上。"),
                   ("换个话题，介绍一下月食。", "月食是地球影子遮住月亮。"),
                   ("请用更简单的话解释。", "月亮进入地球影子里。")]
        self.assertEqual(active_turns(history, "再举个日常比喻。"), [
            (1, "换个话题，介绍一下月食。"),
            (2, "请用更简单的话解释。"),
            (3, "再举个日常比喻。")])


if __name__ == "__main__":
    unittest.main()
