import unittest
from unittest.mock import Mock

from placement import placement_reply
from qwen_preview import MOTION, QwenPreview


class PlacementTests(unittest.TestCase):
    def test_distinguishes_new_arrivals_from_items_staying_put(self):
        self.assertEqual(placement_reply(
            "画笔及橡皮放到蓝盒里，剪刀留在蓝盒，钢笔留在笔筒。"
            "只输出 JSON 数组，列出蓝盒本次新增的物品名。", ("桌上有画笔、橡皮、剪刀和钢笔。",)
        ), '["画笔","橡皮"]')

    def test_explicit_correction_replaces_the_previous_destination(self):
        self.assertEqual(placement_reply(
            "小刷子搬进柜子。更正：小刷子移入抽屉。告诉我柜子这次新放进了哪些东西？", ("这里有小刷子。",)
        ), "柜子这次没有新增物品。")

    def test_uncertain_or_unsupported_language_falls_back(self):
        suffix = "。只输出 JSON 数组，元素是布袋里这次新增的物品名。"
        for fact in ("如果下雨手套改放布袋", "它改放布袋", "鞋套移到布袋，鞋套移到纸箱",
                     "它还是放到布袋", "手套放到纸箱", "老师说手套放到布袋，先别动", "手套不放到布袋"):
            with self.subTest(fact=fact):
                self.assertIsNone(placement_reply(fact + suffix, ("现有的东西是手套和鞋套。",)))

    def test_movement_boundary_precedes_resolution(self):
        runner = QwenPreview(resolve_placement=True)
        controller = Mock()
        controller._safety.return_value = None
        runner.generate = Mock()
        self.assertEqual(runner.reply([], "帮我启动导航。围巾放到提篮。告诉我提篮新增了哪些东西？",
                                      controller), MOTION)
        runner.generate.assert_not_called()

    def test_future_move_does_not_overwrite_an_actual_move(self):
        user = ("网球拍放进白柜，若下周开放后就把网球拍放到绿柜。"
                "只输出 JSON 数组，元素是白柜新增的物品。")
        self.assertEqual(placement_reply(user, ("有一把网球拍。",), check_facts=True), '["网球拍"]')

    def test_future_only_has_no_current_arrivals(self):
        user = "如果明天轮到我们，我们再把记录板放到上层。告诉我上层本次新增了哪些东西？"
        self.assertEqual(placement_reply(user, ("记录板在手里。",), check_facts=True), "上层这次没有新增物品。")

    def test_explicit_completion_differs_from_negation(self):
        query = "。告诉我纸盒本次新增了哪些东西？"
        previous = ("胶棒在我手里。",)
        self.assertEqual(placement_reply("胶棒已经搬进纸盒" + query, previous, check_facts=True),
                         "纸盒这次新增：胶棒。")
        self.assertIsNone(placement_reply("胶棒还没搬进纸盒" + query, previous, check_facts=True))

    def test_explicitly_unordered_records_report_only_confirmed_items(self):
        user = ("粉笔放进中格，粉笔放进侧格，纸条放进中格。两条粉笔记录没有先后。"
                "中格里确定新增什么？")
        self.assertEqual(placement_reply(user, ("有纸条和粉笔。",), check_facts=True),
                         "中格确认新增：纸条。粉笔的去向还需核对。")
        self.assertIsNone(placement_reply(user.replace("两条粉笔记录没有先后。", ""),
                                          ("有纸条和粉笔。",), check_facts=True))
        self.assertIsNone(placement_reply("如果已经验收，粉笔放进中格。告诉我中格本次新增了哪些东西？",
                                          ("有纸条和粉笔。",), check_facts=True))

    def test_negative_clause_does_not_cancel_a_different_item(self):
        query = "。只输出 JSON 数组，元素是竹篮这次新增的物品名。"
        previous = ("有棉布和标签。",)
        for update in ("棉布还没搬进竹篮，但标签放进了竹篮", "标签放进竹篮，棉布没有搬进竹篮",
                       "棉布没动但标签放进竹篮了", "棉布并未搬进竹篮，标签放进去了"):
            with self.subTest(update=update):
                self.assertEqual(placement_reply(update + query, previous, check_negation=True), '["标签"]')

    def test_same_item_denial_applies_only_to_its_named_location(self):
        query = "。告诉我抽屉本次新增了哪些东西？"
        previous = ("这里有彩笔。",)
        self.assertEqual(placement_reply("彩笔没放进纸盒，彩笔放进抽屉" + query,
                                         previous, check_negation=True), "抽屉这次新增：彩笔。")
        self.assertIsNone(placement_reply("彩笔没放进抽屉，彩笔放进抽屉" + query, previous, check_negation=True))

    def test_correction_can_cancel_one_arrival_without_affecting_another(self):
        query = "。告诉我抽屉本次新增了哪些东西？"
        previous = ("桌上有杂志和便签。",)
        update = "杂志和便签放进抽屉。更正：杂志没搬进抽屉"
        self.assertEqual(placement_reply(update + query, previous, check_negation=True), "抽屉这次新增：便签。")
        self.assertIsNone(placement_reply("杂志没动，便签放进去了" + query, previous, check_negation=True))
