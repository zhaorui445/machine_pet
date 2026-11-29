import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "virtual_pet"))

from petlm.behavior_state import BehaviorController
from virtual_pet.fact_ledger_r34 import resolve
from virtual_pet.r34_preview import R34Preview
from virtual_pet.state_calculator_r34 import deterministic_reply


class R34ServingAndWaypointTests(unittest.TestCase):
    def test_change_by_serving_wording_updates_prior_recipe(self):
        history = [("三人份的番薯粥用番薯300克、米150克。", ""),
                   ("这次改按六人份做。", "")]
        result = resolve(history, "新用量多少？")
        self.assertEqual(result.route, "ratio")
        self.assertEqual(result.reply, "番薯600克、米300克。")
        self.assertIn("这次改按六人份做。", [item["user_text"] for item in result.audit])

    def test_waypoint_name_is_kept_without_claiming_arrival_at_final_event(self):
        history = [("19:05从体育馆北门出来，步行到出租车候车点需要7分钟。", ""),
                   ("取寄存的水杯又花了3分钟。", "")]
        answer = deterministic_reply(history, "19:30的聚会能准时到吗？")
        self.assertIn("19:15", answer)
        self.assertIn("出租车候车点", answer)
        self.assertIn("无法判断", answer)

    def test_preview_uses_r34_ratio_route(self):
        candidate = R34Preview()
        history = [("三人份的番薯粥用番薯300克、米150克。", ""),
                   ("这次改按六人份做。", "")]
        answer = candidate.reply(history, "新用量多少？", BehaviorController())
        self.assertEqual(answer, "番薯600克、米300克。")
        self.assertEqual(candidate.last_audit["route"], "r34_ratio")


if __name__ == "__main__":
    unittest.main()
