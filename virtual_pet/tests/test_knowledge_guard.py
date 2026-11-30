import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import knowledge_guard
from app import Pet, Store
from public_search import Hit, PublicSearch


class FakeRunner:
    """A model that would fabricate a wrong plot if it were asked."""

    source = "qwen"

    def __init__(self):
        self.calls = []

    def reply(self, history, user, controller, memories=(), **_kwargs):
        self.calls.append(user)
        return "岛村最后和驹子幸福地生活在一起。"

    def generate(self, messages):
        return "", "stop"


class KnowledgeQuestionTests(unittest.TestCase):
    def test_named_works_with_plot_questions_are_recognized(self):
        for text in ("《雪国》讲了什么？", "《暗黑》的结局是什么？", "《雪国》的作者是谁？",
                     "《暗黑》这部剧的主要剧情是什么？", "雪国讲了什么", "暗黑第一季的结局"):
            self.assertTrue(knowledge_guard.asks_about_work(text), text)

    def test_ordinary_chat_writing_and_opt_out_are_not_redirected(self):
        for text in ("《雪国》好看吗", "帮我写《雪国》的读后感", "别上网查，《雪国》的结局是什么",
                     "我写的小说剧情该怎么改", "今天天气怎么样", "这本书的作者是谁"):
            self.assertFalse(knowledge_guard.asks_about_work(text), text)

    def test_challenges_are_recognized_only_for_short_doubt_messages(self):
        for text in ("你确定吗？", "真的吗", "是不是编的？", "不对吧", "你记错了吧"):
            self.assertTrue(knowledge_guard.is_challenge(text), text)
        for text in ("你确定吗？那明天几点开会", "你好", "《雪国》讲了什么？" * 3):
            self.assertFalse(knowledge_guard.is_challenge(text), text)

    def test_caveat_marks_a_memory_summary_once(self):
        marked = knowledge_guard.with_caveat("岛村三次前往雪国。")
        self.assertIn(knowledge_guard.CAVEAT, marked)
        self.assertEqual(knowledge_guard.with_caveat(marked), marked)

    def test_challenge_reply_retracts_and_offers_a_lookup(self):
        reply = knowledge_guard.challenge_reply("《雪国》讲了什么？", lookup_available=True)
        self.assertIn("凭本地记忆", reply)
        self.assertIn("联网", reply)
        self.assertNotIn("岛村", reply)

    def test_challenge_reply_without_lookup_says_so(self):
        reply = knowledge_guard.challenge_reply("《雪国》讲了什么？", lookup_available=False)
        self.assertIn("没有开启联网", reply)


class SearchRoutingTests(unittest.TestCase):
    def test_plot_question_selects_the_encyclopedia_provider(self):
        class Stub(PublicSearch):
            def __init__(self):
                super().__init__()
                self.chinese_first = False
                self.queries = []

            def wiki(self, name):
                self.queries.append(name)
                yield Hit("雪国", "《雪国》是日本作家川端康成的中篇小说，讲述岛村三次前往雪国。",
                          "https://zh.wikipedia.org/wiki/雪国")

        search = Stub()

        def generate(messages):
            return ('{"answer":"《雪国》是川端康成的中篇小说。","sources":[1]}', "stop")

        self.assertTrue(search.should_check_first("《雪国》讲了什么？", "gentle"))
        answer = search.reply("《雪国》讲了什么？", "", "gentle", generate)
        self.assertEqual(search.queries, ["雪国"])
        self.assertIn("川端康成", answer)
        self.assertIn("来源：雪国｜https://zh.wikipedia.org/wiki/雪国", answer)

    def test_opt_out_blocks_the_lookup(self):
        class Stub(PublicSearch):
            def wiki(self, name):
                raise AssertionError("lookup must not run")

        self.assertFalse(Stub().should_check_first("别上网查，《雪国》讲了什么？", "gentle"))
        self.assertIsNone(Stub().reply("别上网查，《雪国》讲了什么？", "", "gentle", None))


class PetKnowledgeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.store = Store(Path(self.temp.name) / "pet.sqlite3")

    def tearDown(self):
        self.temp.cleanup()

    def test_online_plot_question_uses_sources_instead_of_the_model(self):
        class Search:
            scope = "测试来源"

            def __init__(self):
                self.calls = []

            def should_check_first(self, message, style):
                return False

            def reply(self, message, offline, style, generate):
                self.calls.append(message)
                return "《雪国》讲述岛村三次前往雪国。\n来源：雪国｜https://zh.wikipedia.org/wiki/雪国"

        search = Search()
        runner = FakeRunner()
        pet = Pet(self.store, model_runner=runner, web_search=search)
        self.store.update_settings({"online": True})
        result = pet.chat("《雪国》讲了什么？")
        self.assertEqual(len(search.calls), 1)
        self.assertEqual(runner.calls, [])
        self.assertIn("来源：雪国", result["reply"])
        self.assertEqual(result["source"], "web_search")

    def test_offline_plot_question_is_declined_instead_of_invented(self):
        runner = FakeRunner()
        pet = Pet(self.store, model_runner=runner, web_search=PublicSearch())
        result = pet.chat("《雪国》讲了什么？")
        self.assertEqual(runner.calls, [])
        self.assertIn("记不准", result["reply"])
        self.assertIn("联网", result["reply"])
        self.assertEqual(result["source"], "local")

    def test_offline_challenge_retracts_and_points_online(self):
        runner = FakeRunner()
        pet = Pet(self.store, model_runner=runner, web_search=PublicSearch())
        pet.chat("《暗黑》的结局是什么？")
        result = pet.chat("你确定吗？")
        self.assertEqual(runner.calls, [])
        self.assertIn("凭本地记忆", result["reply"])
        self.assertIn("联网", result["reply"])
        self.assertEqual(result["source"], "local")

    def test_online_challenge_looks_the_previous_question_up_again(self):
        class Search:
            scope = "测试来源"

            def __init__(self):
                self.calls = []

            def should_check_first(self, message, style):
                return False

            def reply(self, message, offline, style, generate):
                self.calls.append(message)
                return "《暗黑》是德国科幻剧，故事发生在温登。\n来源：闇｜https://zh.wikipedia.org/wiki/闇"

        search = Search()
        pet = Pet(self.store, model_runner=FakeRunner(), web_search=search)
        self.store.update_settings({"online": True})
        pet.chat("《暗黑》的结局是什么？")
        result = pet.chat("你确定吗？")
        self.assertEqual(search.calls, ["《暗黑》的结局是什么？", "《暗黑》的结局是什么？"])
        self.assertIn("来源：闇", result["reply"])

    def test_plot_question_without_lookup_is_declined(self):
        runner = FakeRunner()
        pet = Pet(self.store, model_runner=runner)
        result = pet.chat("《暗黑》的结局是什么？")
        self.assertEqual(runner.calls, [])
        self.assertIn("记不准", result["reply"])


if __name__ == "__main__":
    unittest.main()
