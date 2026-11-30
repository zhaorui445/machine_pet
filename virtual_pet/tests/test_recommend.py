import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import recommend
from app import Pet, Store


class RecommendTests(unittest.TestCase):
    def setUp(self):
        recommend.STATE["domain"] = None
        recommend.STATE["shown"] = {}

    def test_request_returns_three_options(self):
        text = recommend.reply("推荐一部动画", "child")
        self.assertIn("这几个动画", text)
        self.assertEqual(text.count("——"), 3)
        self.assertIn("换一批", text)

    def test_dislike_rotates_to_new_options(self):
        first = recommend.reply("推荐一部动画", "child")
        second = recommend.reply("不喜欢", "child")
        self.assertNotEqual(first, second)
        names_first = {line.split("——")[0].split(". ")[1] for line in first.splitlines() if "——" in line}
        names_second = {line.split("——")[0].split(". ")[1] for line in second.splitlines() if "——" in line}
        self.assertFalse(names_first & names_second)

    def test_tag_feedback_narrows_the_batch(self):
        text = recommend.reply("推荐个搞笑的电影", "adult")
        self.assertIn("电影", text)
        self.assertIn("——", text)

    def test_plain_chat_is_not_intercepted(self):
        self.assertIsNone(recommend.reply("今天天气真好"))
        self.assertIsNone(recommend.reply("我不喜欢下雨"))


class FakeRunner:
    source = "qwen"
    audience_modes = True

    def __init__(self):
        self.calls = []

    def reply(self, history, user, controller, memories=(), **_kwargs):
        self.calls.append(user)
        return "模型回复。"

    def generate(self, messages):
        return "", "stop"


class AppRecommendTests(unittest.TestCase):
    def setUp(self):
        recommend.STATE["domain"] = None
        recommend.STATE["shown"] = {}
        self.temp = tempfile.TemporaryDirectory()
        self.store = Store(Path(self.temp.name) / "pet.sqlite3")

    def tearDown(self):
        self.temp.cleanup()

    def test_recommendation_skips_the_model(self):
        runner = FakeRunner()
        pet = Pet(self.store, model_runner=runner)
        self.store.update_settings({"style": "child"})
        result = pet.chat("推荐一部动画")
        self.assertEqual(runner.calls, [])
        self.assertIn("动画", result["reply"])
        self.assertEqual(result["source"], "local")


if __name__ == "__main__":
    unittest.main()


class TypeOnlyTests(unittest.TestCase):
    def setUp(self):
        recommend.STATE["domain"] = None
        recommend.STATE["shown"] = {}

    def test_type_words_alone_are_requests(self):
        for text in ("动画", "搞笑的", "那来个动画吧", "来个电影"):
            self.assertTrue(recommend.type_only(text), text)
        for text in ("我今天看了动画", "看电影好累", "推荐个游戏"):
            self.assertFalse(recommend.type_only(text), text)

    def test_bare_type_returns_options(self):
        text = recommend.reply("动画", "child")
        self.assertIn("动画", text)
        self.assertIn("——", text)

    def test_tag_after_a_type_narrows(self):
        recommend.reply("动画", "child")
        text = recommend.reply("搞笑的", "child")
        self.assertIn("——", text)


class AdultPoolTests(unittest.TestCase):
    def setUp(self):
        recommend.STATE["domain"] = None
        recommend.STATE["shown"] = {}

    def test_adult_film_pool_has_at_least_twelve_unique(self):
        names = set()
        for _ in range(5):
            text = recommend.reply("推荐个电影", "adult")
            names |= {line.split("——")[0].split(". ")[1]
                      for line in text.splitlines() if "——" in line}
        self.assertGreaterEqual(len(names), 12)

    def test_child_pool_excludes_adult_only_titles(self):
        recommend.STATE["domain"] = None
        recommend.STATE["shown"] = {}
        text = recommend.reply("推荐个电影", "child")
        self.assertNotIn("肖申克", text)
        self.assertNotIn("让子弹飞", text)


class AdultNewDomainTests(unittest.TestCase):
    def setUp(self):
        recommend.STATE["domain"] = None
        recommend.STATE["shown"] = {}

    def test_adult_series_and_documentary_are_supported(self):
        self.assertIn("权力的游戏", recommend.reply("推荐个剧集", "adult"))
        self.assertIn("地球脉动", recommend.reply("推荐个纪录片", "adult"))

    def test_child_has_no_adult_series_pool(self):
        self.assertIsNone(recommend.reply("推荐个剧集", "child"))

    def test_adult_pools_are_much_larger(self):
        recommend.STATE["domain"] = None
        recommend.STATE["shown"] = {}
        names = set()
        for _ in range(8):
            text = recommend.reply("推荐个电影", "adult")
            names |= {line.split("——")[0].split(". ")[1]
                      for line in text.splitlines() if "——" in line}
        self.assertGreaterEqual(len(names), 18)


class MatureGateTests(unittest.TestCase):
    def setUp(self):
        recommend.STATE["domain"] = None
        recommend.STATE["shown"] = {}

    def test_mature_list_only_when_enabled_and_asked(self):
        self.assertIn("默认关闭", recommend.reply("有没有成人向的电影", "adult"))
        text = recommend.reply("有没有成人向的电影", "adult", allow_mature=True)
        self.assertIn("不适合未成年人", text)
        self.assertIn("搏击俱乐部", text)

    def test_normal_list_never_includes_mature_titles(self):
        recommend.STATE["domain"] = None
        recommend.STATE["shown"] = {}
        text = recommend.reply("推荐个电影", "adult", allow_mature=True)
        self.assertNotIn("搏击俱乐部", text)
        self.assertNotIn("发条橙", text)

    def test_children_never_get_mature_lists(self):
        self.assertIsNone(recommend.reply("有没有成人向的电影", "child"))


class MatureToggleTests(unittest.TestCase):
    def setUp(self):
        recommend.STATE["domain"] = None
        recommend.STATE["shown"] = {}

    def test_disabled_by_default(self):
        self.assertIn("默认关闭", recommend.reply("有没有成人向的游戏", "adult"))

    def test_tag_filters_mature_pool(self):
        text = recommend.reply("有没有成人向的悬疑片", "adult", allow_mature=True)
        self.assertIn("七宗罪", text)
        self.assertNotIn("搏击俱乐部", text)

    def test_horror_request_respects_the_toggle(self):
        self.assertIn("默认关闭", recommend.reply("推荐个恐怖电影", "adult"))
        self.assertIn("闪灵", recommend.reply("推荐个恐怖电影", "adult", allow_mature=True))


class AppMatureSettingsTests(unittest.TestCase):
    def setUp(self):
        recommend.STATE["domain"] = None
        recommend.STATE["shown"] = {}
        self.temp = tempfile.TemporaryDirectory()
        self.store = Store(Path(self.temp.name) / "pet.sqlite3")

    def tearDown(self):
        self.temp.cleanup()

    def test_default_off_then_can_be_enabled(self):
        pet = Pet(self.store, model_runner=FakeRunner())
        self.store.update_settings({"style": "adult"})
        self.assertFalse(self.store.state()["settings"]["mature"])
        first = pet.chat("有没有成人向的电影")
        self.assertIn("默认关闭", first["reply"])
        self.store.update_settings({"mature": True})
        second = pet.chat("有没有成人向的电影")
        self.assertIn("搏击俱乐部", second["reply"])
