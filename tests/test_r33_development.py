import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "virtual_pet"))

from petlm.behavior_state import BehaviorController
from virtual_pet.fact_ledger_r33 import resolve
from virtual_pet.r33_preview import R33Preview


class R33LatestStatusTests(unittest.TestCase):
    def test_later_report_replaces_older_report_but_not_current_verification(self):
        history = [("08:12楼宇系统显示东门读卡失败。", ""),
                   ("08:46维护人员记录重启后刷卡成功。", ""),
                   ("09:05还没有复测。", "")]
        result = resolve(history, "现在能确认东门稳定正常吗？")
        self.assertEqual(result.route, "reported_status")
        self.assertIn("08:46", result.reply)
        self.assertIn("维护人员", result.reply)
        self.assertNotIn("08:12", result.reply)
        self.assertIn("当前状态无法确认", result.reply)

    def test_candidate_routes_reported_status_before_older_fallback(self):
        candidate = R33Preview()
        history = [("08:12楼宇系统显示东门读卡失败。", ""),
                   ("08:46维护人员记录重启后刷卡成功。", ""),
                   ("09:05还没有复测。", "")]
        answer = candidate.reply(history, "现在能确认东门稳定正常吗？", BehaviorController())
        self.assertIn("08:46", answer)
        self.assertNotIn("08:12", answer)
        self.assertEqual(candidate.last_audit["route"], "r33_reported_status")


if __name__ == "__main__":
    unittest.main()
