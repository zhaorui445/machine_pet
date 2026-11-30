import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import mood
from petlm.behavior_state import BehaviorController
from qwen_preview import QwenPreview


class AffectTests(unittest.TestCase):
    def setUp(self):
        mood.STATE = mood.Mood()
        mood._PATH = None

    def test_common_emotions_are_recognized(self):
        cases = {
            "今天上班好累啊": "tired",
            "被领导当众批评了，有点难受": "sad",
            "太好了！我升职了": "happy",
            "下周可以去旅行了！": "happy",
            "我有点生气": "angry",
            "最近总是睡不着，压力大": "anxious",
            "一个人住久了，感觉孤单": "lonely",
        }
        for text, label in cases.items():
            self.assertEqual(mood.detect(text).label, label, text)

    def test_negation_and_plain_chat_stay_neutral(self):
        for text in ("我不难过", "今天几点了", "帮我记一下明天开会"):
            self.assertEqual(mood.detect(text).label, "neutral", text)

    def test_strong_words_raise_intensity(self):
        self.assertGreater(mood.detect("我特别特别难过").intensity,
                           mood.detect("我有点难过").intensity)


class MoodStateTests(unittest.TestCase):
    def test_comfort_lowers_mood_and_brings_closer(self):
        before = mood.Mood(valence=0.2, closeness=0.3, updated=0)
        after = before.apply(mood.Affect("sad", 0.8), now=100)
        self.assertLess(after.valence, before.valence)
        self.assertGreater(after.closeness, before.closeness)

    def test_mood_decays_toward_calm_over_time(self):
        sad = mood.Mood(valence=-0.8, updated=1_000_000)
        later = sad.decayed(1_000_000 + 3600 * 6)
        self.assertGreater(later.valence, sad.valence)

    def test_prompt_line_names_the_reply_mode(self):
        line = mood.prompt_line(mood.Affect("sad", 0.8), mood.Mood(valence=-0.3))
        self.assertIn("难过", line)
        self.assertIn("不给", line)


class OffToneTests(unittest.TestCase):
    def test_unsolicited_advice_is_flagged(self):
        self.assertTrue(mood.off_tone("可以试试深呼吸，建议你早点休息。", "今天上班好累啊"))
        self.assertFalse(mood.off_tone("可以试试深呼吸。", "你觉得我该怎么放松？"))

    def test_food_only_when_the_user_raised_it(self):
        self.assertTrue(mood.off_tone("要不要吃点早餐？", "被领导批评了"))
        self.assertFalse(mood.off_tone("早餐吃点热的吧。", "早上没吃早餐，好饿"))

    def test_invented_personal_history_is_flagged(self):
        self.assertTrue(mood.off_tone("我之前住宿舍时也这样。", "室友不洗碗，好烦"))
        self.assertFalse(mood.off_tone("室友不洗碗确实挺烦的。", "室友不洗碗，好烦"))

    def test_question_count_does_not_trigger_a_retry(self):
        # Extra questions are trimmed after generation, not regenerated.
        self.assertFalse(mood.off_tone("真的吗？后来呢？去哪？", "我升职了"))
        self.assertFalse(mood.off_tone("真的吗？后来呢？", "我升职了"))

    def test_extra_questions_are_trimmed_to_two(self):
        self.assertEqual(mood.trim_questions("真好！后来呢？去哪？什么时候？"), "真好！后来呢？去哪？")
        self.assertEqual(mood.trim_questions("就一句。"), "就一句。")

    def test_length_capped_reply_is_cut_to_finished_sentence(self):
        self.assertEqual(mood.complete_sentences("今天先歇会儿吧。我也觉得累"), "今天先歇会儿吧。")
        self.assertEqual(mood.complete_sentences("今天先歇会儿吧。"), "今天先歇会儿吧。")


class ToneIntegrationTests(unittest.TestCase):
    def setUp(self):
        mood.STATE = mood.Mood()
        mood._PATH = None

    def test_advice_first_answer_is_retried_once(self):
        replies = iter(["建议你调整心态，可以试试深呼吸。",
                        "被当众批评挺难受的，换谁都会觉得憋屈。后来呢？"])
        preview = QwenPreview(review_evidence=True, current_question=True, writing_candidate=True,
                              source_candidate=True, grounded_writing=True, care_advice=True,
                              care_revision=True, care_contract=True, practical_followup=True)
        calls = []

        def fake_generate(messages):
            calls.append(messages[0]["content"])
            return next(replies), "stop"

        preview.generate = fake_generate
        answer = preview.reply([], "被领导当众批评了，有点难受", BehaviorController(), (), "小满", "gentle")
        self.assertEqual(len(calls), 2)
        self.assertIn("憋屈", answer)
        self.assertNotIn("调整心态", answer)
        self.assertIn("不给建议", calls[1])


if __name__ == "__main__":
    unittest.main()
