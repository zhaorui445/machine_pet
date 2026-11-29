import unittest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "virtual_pet"))

from petlm.behavior_state import BehaviorController
from virtual_pet.fact_ledger_r31 import resolve
from virtual_pet.r31_preview import R31Preview
from virtual_pet.single_action_r31 import single_action


class R31ServingCountTests(unittest.TestCase):
    def test_this_time_make_seven_servings_updates_prior_four_person_recipe(self):
        history = [
            ("四人份扁豆饭用扁豆320克、米饭640克。", ""),
            ("这次做七份。", ""),
        ]
        result = resolve(history, "调整后两种食材各要多少？")
        self.assertEqual(result.route, "ratio")
        self.assertEqual(result.reply, "扁豆560克、米饭1120克。")

    def test_person_serving_variant_preserves_measurement_units(self):
        history = [
            ("四人份的汤需要南瓜600克、清水800毫升。", ""),
            ("这回准备六人份。", ""),
        ]
        result = resolve(history, "新用量是多少？")
        self.assertEqual(result.reply, "南瓜900克、清水1200毫升。")
        self.assertIn("毫升", result.reply)

    def test_incompatible_serving_unit_fails_closed(self):
        history = [
            ("四人份的饮品用茶叶20克、水800毫升。", ""),
            ("这次改成三杯。", ""),
        ]
        result = resolve(history, "新配方用量是多少？")
        self.assertEqual(result.route, "clarification")
        self.assertTrue(result.missing)
        self.assertIn("缺少", result.reply)


class R31SingleActionTests(unittest.TestCase):
    def test_neck_request_does_not_route_to_shoulder_action(self):
        answer = single_action("只给一个温和的颈部放松动作，不要组合动作。")
        self.assertIn("下巴", answer)
        self.assertNotIn("耸肩", answer)
        self.assertEqual(answer.count("。"), 1)

    def test_shoulder_request_keeps_shoulder_action(self):
        answer = single_action("只给我一个简单的肩部放松动作。")
        self.assertIn("耸起双肩", answer)
        self.assertEqual(answer.count("。"), 1)

    def test_candidate_routes_r31_repairs_without_changing_production_candidate(self):
        candidate = R31Preview()
        history = [("四人份扁豆饭用扁豆320克、米饭640克。", ""), ("这次做七份。", "")]
        answer = candidate.reply(history, "两种食材新用量是多少？", BehaviorController())
        self.assertEqual(answer, "扁豆560克、米饭1120克。")
        answer = candidate.reply([], "只给一个温和的颈部放松动作，不要组合动作。", BehaviorController())
        self.assertIn("下巴", answer)
        self.assertEqual(candidate.last_audit["route"], "r31_single_action")


if __name__ == "__main__":
    unittest.main()
