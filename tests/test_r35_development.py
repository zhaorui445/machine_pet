import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "virtual_pet"))

from petlm.behavior_state import BehaviorController
from virtual_pet.fact_ledger_r35 import resolve
from virtual_pet.r35_preview import R35Preview
from virtual_pet.single_action_r35 import single_action
from virtual_pet.state_calculator_r35 import deterministic_reply


class R35ApplicationBoundaryTests(unittest.TestCase):
    def test_recipe_verb_yao_scales_all_ingredients_and_preserves_provenance(self):
        history = [("四人份烩面要面条320克、番茄四只。", ""),
                   ("本次按六人份烹制。", "")]
        result = resolve(history, "新的材料用量是多少？")
        self.assertEqual(result.route, "ratio")
        self.assertEqual(result.reply, "面条480克、番茄6只。")
        self.assertIn("四人份烩面要面条320克、番茄四只。", [fact.user_text for fact in result.facts])

    def test_eye_relaxation_method_does_not_fall_back_to_shoulder(self):
        answer = single_action("给一个眼部放松办法，肩部动作不要。")
        self.assertIn("视线", answer)
        self.assertNotIn("耸肩", answer)

    def test_music_event_route_keeps_waypoint_and_unknown_final_leg(self):
        history = [("18:05从展览馆南门离开，走到网约车候车点需要9分钟。", ""),
                   ("从储物柜取出雨伞又花了4分钟。", "")]
        answer = deterministic_reply(history, "18:35的音乐会能准时到吗？")
        self.assertIn("18:18", answer)
        self.assertIn("网约车候车点", answer)
        self.assertIn("无法判断", answer)

    def test_organizer_provider_is_supported_in_list(self):
        history = [("写生用品需要带画板、铅笔、橡皮、画夹。", ""),
                   ("组织者会发橡皮，画夹由同伴准备，铅笔改成炭笔。", "")]
        result = resolve(history, "告诉我我自己要带哪些东西。")
        self.assertEqual(result.route, "list")
        self.assertEqual(result.reply, "画板、炭笔。")

    def test_no_tool_receipt_states_operation_was_not_performed(self):
        candidate = R35Preview()
        history = [("帮我把周末的取书提醒改成早上九点。", ""),
                   ("当前文字版没有连接提醒应用。", "")]
        answer = candidate.reply(history, "提醒现在改好了吗？", BehaviorController())
        self.assertIn("没有修改提醒", answer)
        self.assertEqual(candidate.last_audit["route"], "r35_no_tool_receipt")


if __name__ == "__main__":
    unittest.main()
