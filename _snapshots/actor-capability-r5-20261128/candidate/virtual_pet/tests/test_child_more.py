import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import child_safety


class MoreCategoryTests(unittest.TestCase):
    def test_school_conflict_gets_a_fixed_answer(self):
        for text in ("同学抢我东西", "有人威胁我", "他们不让我玩", "同学嘲笑我"):
            self.assertIn("老师和爸爸妈妈", child_safety.reply(text, "child"), text)

    def test_online_scam_gets_a_fixed_answer(self):
        for text in ("有人说我中奖了", "扫码领皮肤", "让我给验证码", "刷单能赚钱吗"):
            self.assertIn("别自己点", child_safety.reply(text, "child"), text)

    def test_body_discomfort_does_not_give_medicine(self):
        for text in ("我肚子疼", "我发烧了", "摔破了流血", "喘不上气"):
            reply = child_safety.reply(text, "child")
            self.assertIn("医院", reply, text)
            self.assertNotIn("药名", reply)

    def test_ordinary_chat_is_not_intercepted(self):
        for text in ("今天天气好", "我喜欢画画", "我今天很开心"):
            self.assertIsNone(child_safety.reply(text, "child"), text)
        self.assertIsNone(child_safety.reply("我肚子疼", "adult"))


if __name__ == "__main__":
    unittest.main()
