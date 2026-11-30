import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "virtual_pet"))

from petlm.behavior_state import BehaviorController
from virtual_pet.fact_ledger_r36 import resolve
from virtual_pet.r36_preview import R36Preview
from virtual_pet.state_calculator_r36 import deterministic_reply


class R36BoundaryTests(unittest.TestCase):
    def test_this_round_change_by_servings_updates_recipe_and_keeps_raw_evidence(self):
        history = [("三人份烤根茎菜要土豆450克、胡萝卜300克。", ""),
                   ("本轮改按五人份烹制。", "")]
        result = resolve(history, "两种材料的新用量各是多少？")
        self.assertEqual(result.route, "ratio")
        self.assertEqual(result.reply, "土豆750克、胡萝卜500克。")
        self.assertIn("本轮改按五人份烹制。", [entry.get("user_text") for entry in result.audit])

    def test_unavailable_reminder_tool_yields_explicit_not_done_receipt(self):
        candidate = R36Preview()
        history = [("把明晚的浇花提醒改到九点。", ""),
                   ("此文字版无法连接提醒应用。", "")]
        answer = candidate.reply(history, "那提醒现在已经改了吗？", BehaviorController())
        self.assertEqual(answer, "我没有修改提醒；当前文字版无法连接提醒应用。")
        self.assertEqual(candidate.last_audit["route"], "r36_no_tool_receipt")
        self.assertIn("此文字版无法连接提醒应用。", candidate.last_audit["evidence"])

    def test_schedule_push_to_wording_updates_only_matching_event(self):
        history = [("周五09:25去洗衣店，12:50取相框，20:00参加线上读书会。", ""),
                   ("洗衣店提前至09:10，读书会推迟至20:20，取相框不变。", "")]
        answer = deterministic_reply(history, "只列现在的三项时间和事项。")
        self.assertEqual(answer, "周五09:10去洗衣店；周五12:50取相框；周五20:20参加线上读书会。")

    def test_logistics_specialist_is_kept_as_latest_report_source(self):
        history = [("10:15客服工单记载包裹外箱破损。", ""),
                   ("11:05物流专员记录重新包装后交由承运方。", ""),
                   ("11:30没有新的扫描。", "")]
        result = resolve(history, "当前能确认包裹已经到本地站了吗？")
        self.assertEqual(result.route, "reported_status")
        self.assertIn("11:05", result.reply)
        self.assertIn("物流专员", result.reply)
        self.assertIn("当前状态无法确认", result.reply)
        self.assertNotIn("10:15", result.reply)

    def test_previous_serving_wording_still_works(self):
        history = [("四人份南瓜汤用南瓜600克、牛奶400毫升。", ""),
                   ("今晚按六人份准备。", "")]
        result = resolve(history, "新用量是多少？")
        self.assertEqual(result.reply, "南瓜900克、牛奶600毫升。")


if __name__ == "__main__":
    unittest.main()
