import unittest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "virtual_pet"))
from virtual_pet.single_action_r28 import single_action
from virtual_pet.state_calculator_r28 import deterministic_reply
from virtual_pet.r28_preview import R28Preview
from petlm.behavior_state import BehaviorController


class R28ScheduleTests(unittest.TestCase):
    def test_updated_event_replaces_old_time_and_keeps_unchanged_item(self):
        history = [("周二09:10送琴谱，15:40去修拉链。", "旧答复可能重复过09:10。"),
                   ("送琴谱改到09:45，修拉链仍在15:40。", "")]
        answer = deterministic_reply(history, "只写当前两项，按时间先后。")
        self.assertEqual(answer, "周二09:45送琴谱；周二15:40去修拉链。")
        self.assertNotIn("09:10", answer)

    def test_two_local_updates_do_not_change_the_third_event(self):
        history = [("周日08:30还书，11:15买菜，16:20接孩子。", ""),
                   ("还书改到09:00，接孩子改到16:45，买菜时间不变。", "")]
        answer = deterministic_reply(history, "按时间列出三项当前安排。")
        self.assertEqual(answer, "周日09:00还书；周日11:15买菜；周日16:45接孩子。")
        self.assertNotIn("08:30", answer)

    def test_earlier_and_delayed_wording_updates_current_time(self):
        history = [("周六09:40去图书馆还书，12:15取眼镜，17:30参加排练。", ""),
                   ("还书改成10:05，取眼镜提前到11:50，排练时间不动。", "")]
        answer = deterministic_reply(history, "按时间列出当前三项。")
        self.assertEqual(answer, "周六10:05去图书馆还书；周六11:50取眼镜；周六17:30参加排练。")

    def test_unmatched_update_falls_back_instead_of_guessing_event(self):
        history = [("周五09:00去取书，14:00去买菜。", ""),
                   ("课程改到10:00。", "")]
        answer = deterministic_reply(history, "按时间整理这两项安排。")
        self.assertIsNone(answer)

    def test_known_partial_route_keeps_arrival_unknown(self):
        history = [("14:12离开体育馆，走到东侧门口要8分钟。", ""),
                   ("取寄存物又用了5分钟。", "")]
        answer = deterministic_reply(history, "14:40的集合能准时到吗？")
        self.assertIn("14:25", answer)
        self.assertIn("15分钟", answer)
        self.assertIn("无法判断能否准时", answer)

    def test_departure_and_pickup_wording_keeps_later_leg_unknown(self):
        history = [("13:48从展览馆出来，走到路边接送点要7分钟。", ""),
                   ("取出储物柜里的外套又花了4分钟。", "")]
        answer = deterministic_reply(history, "14:10集合来得及吗？")
        self.assertIn("13:59", answer)
        self.assertIn("11分钟", answer)
        self.assertIn("无法判断能否准时", answer)

    def test_inventory_with_changed_verb_fails_closed(self):
        history = [("店里进了八包灯泡，每包六只。", ""),
                   ("卖出了十五只，另外两只灯泡坏掉后补了新灯泡。", "")]
        answer = deterministic_reply(history, "现在完好库存还有多少只？")
        self.assertIn("无法可靠计算", answer)
        self.assertIn("坏件是否计入", answer)


class R28SingleActionTests(unittest.TestCase):
    def test_finger_request_returns_one_short_action(self):
        answer = single_action("给我一个不分步骤的手指放松动作，最多一句话。")
        self.assertEqual(answer, "慢慢张开五指，再自然收拢，连续做一分钟即可。")
        self.assertEqual(answer.count("。"), 1)
        self.assertNotIn("\n", answer)

    def test_eye_action_respects_the_requested_duration(self):
        answer = single_action("给我一个一分钟内的眼睛休息动作，只说一项。")
        self.assertIn("一分钟", answer)
        self.assertEqual(answer.count("。"), 1)

    def test_status_uses_latest_supported_repair_report(self):
        history = [("06:55值班记录称冷藏柜温度报警。", ""),
                   ("07:35维修单写着调整探头后试机正常。", "")]
        answer = R28Preview().reply(history + [("08:20没有新检查。", "")],
                                   "能确定现在温度正常吗？", BehaviorController())
        self.assertIn("07:35", answer)
        self.assertIn("维修单", answer)
        self.assertIn("当前状态无法确认", answer)
        self.assertNotIn("06:55", answer)

    def test_list_exclusion_variant_is_respected(self):
        history = [("手工市集要带剪刀、包装纸、印章、零钱袋。", ""),
                   ("印章由主办方提供，零钱袋不必我拿，包装纸换成牛皮纸。", "")]
        answer = R28Preview().reply(history, "只写我需要准备的物品。", BehaviorController())
        self.assertEqual(answer, "剪刀、牛皮纸。")

    def test_self_prepare_question_routes_to_existing_list(self):
        history = [("摄影课用品：相机带、备用电池、镜头纸、收纳袋。", ""),
                   ("备用电池老师会发，收纳袋不必我带，镜头纸换成清洁布。", "")]
        answer = R28Preview().reply(history, "我自备什么？", BehaviorController())
        self.assertEqual(answer, "相机带、清洁布。")

    def test_regular_single_action_intent_does_not_trigger_for_small_talk(self):
        self.assertIsNone(single_action("我今天走了很多路，手腕有点累。"))


if __name__ == "__main__":
    unittest.main()
