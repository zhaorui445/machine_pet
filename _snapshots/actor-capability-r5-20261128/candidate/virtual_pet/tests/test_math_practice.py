from unittest.mock import patch

from math_practice import reply
from petlm.behavior_state import BehaviorController
from qwen_preview import QwenPreview


PROMPT = "我现在想做高数题了，给我出几道题。"


def test_explicit_higher_math_practice_request_gets_complete_exercises_without_generation():
    runner = QwenPreview(current_question=True)
    controller = BehaviorController()

    with patch("qwen_preview.generate_for", side_effect=AssertionError("should use local practice set")):
        answer = runner.reply([], PROMPT, controller)

    assert controller.last_source == "local_plan"
    assert "给你 3 道高等数学练习题" in answer
    assert all(f"{number}." in answer for number in range(1, 4))


def test_higher_math_practice_sets_rotate_after_prior_requests():
    history = [(PROMPT, "第一组练习题。")]

    first = reply([], PROMPT)
    second = reply(history, PROMPT)

    assert first != second
    assert "e^x-1-x" in first
    assert "sin x-x" in second


def test_math_question_is_not_intercepted_without_an_exercise_request():
    assert reply([], "高数中的洛必达法则是什么？") is None
