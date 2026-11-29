import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "virtual_pet"))

from petlm.behavior_state import BehaviorController
from virtual_pet.fact_ledger_r32 import resolve
from virtual_pet.r32_preview import R32Preview
from virtual_pet.single_action_r32 import single_action
from virtual_pet.state_calculator_r32 import deterministic_reply


class R32PortionAndListTests(unittest.TestCase):
    def test_tonight_six_person_servings_scales_prior_recipe(self):
        history = [("四人份南瓜汤用南瓜600克、牛奶400毫升。", ""),
                   ("今晚按六人份准备。", "")]
        result = resolve(history, "新用量是多少？")
        self.assertEqual(result.route, "ratio")
        self.assertEqual(result.reply, "南瓜900克、牛奶600毫升。")

    def test_count_unit_zhi_is_preserved(self):
        history = [("三人份苹果粥用燕麦150克、苹果三只。", ""),
                   ("这顿按照五人份来做。", "")]
        result = resolve(history, "新配方用量是多少？")
        self.assertEqual(result.reply, "燕麦250克、苹果5只。")

    def test_natural_equipment_list_applies_provider_exclusion_and_replacement(self):
        history = [("露营装备需要带雨衣、头灯、水壶、折叠垫。", ""),
                   ("队友会带头灯，水壶不需要我带，折叠垫改成坐垫。", "")]
        result = resolve(history, "只列我自己负责准备的东西。")
        self.assertEqual(result.route, "list")
        self.assertEqual(result.reply, "雨衣、坐垫。")
        self.assertTrue(all(fact.user_text == "露营装备需要带雨衣、头灯、水壶、折叠垫。"
                            for fact in result.facts if fact.turn == 0))


class R32RoutingAndBoundaryTests(unittest.TestCase):
    def test_positive_shoulder_target_wins_over_negated_neck_clause(self):
        answer = single_action("给一个肩部放松动作，不要说颈部动作。")
        self.assertIn("耸起双肩", answer)
        self.assertNotIn("下巴", answer)

    def test_neck_target_stays_distinct_from_negated_shoulder(self):
        answer = single_action("给一个温和的颈部放松动作，肩部不要。")
        self.assertIn("下巴", answer)
        self.assertNotIn("耸肩", answer)

    def test_partial_route_reports_intermediate_arrival_without_claiming_success(self):
        history = [("17:20从科技馆东门离开，走到公交站要8分钟。", ""),
                   ("从寄物柜取回书又用了5分钟。", "")]
        answer = deterministic_reply(history, "17:50的演讲能赶上吗？")
        self.assertIn("17:33", answer)
        self.assertIn("公交站", answer)
        self.assertIn("17分钟", answer)
        self.assertIn("无法判断", answer)
        self.assertNotIn("能赶上。", answer)

    def test_candidate_applies_routes_before_model_fallback(self):
        candidate = R32Preview()
        history = [("四人份南瓜汤用南瓜600克、牛奶400毫升。", ""),
                   ("今晚按六人份准备。", "")]
        self.assertEqual(candidate.reply(history, "新用量是多少？", BehaviorController()),
                         "南瓜900克、牛奶600毫升。")
        self.assertEqual(candidate.last_audit["route"], "r32_ratio")


if __name__ == "__main__":
    unittest.main()
