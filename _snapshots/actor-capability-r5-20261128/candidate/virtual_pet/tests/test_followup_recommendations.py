from conversation_topic import elliptical, resolve
from recommendation_guard import recommend


def test_more_recommendations_is_an_elliptical_followup():
    for utterance in ("多推荐一些", "再多推荐一些", "多给我几个", "多介绍几种"):
        assert elliptical(utterance), utterance


def test_more_recommendations_use_the_latest_meal_topic_not_old_astronomy():
    history = [
        ("我最近在看天文书，有没有推荐？", "可以看看天文入门读物。"),
        ("早餐想吃清淡一些，有什么推荐？", "可以试试南瓜小米粥和青菜豆腐汤配米饭。"),
    ]

    frame, clarification = resolve(history, "多推荐一些")
    answer, audit = recommend(history, "多推荐一些")

    assert clarification is None
    assert frame is not None and "早餐想吃清淡一些" in frame.anchor
    assert audit["route"] == "grounded_recommendation"
    assert "天文" not in answer
    assert "南瓜小米粥" not in answer
    assert "青菜豆腐汤配米饭" not in answer
    assert any(name in answer for name in ("番茄鸡蛋面", "土豆胡萝卜焖饭", "菠菜鸡蛋面"))


def test_unanchored_ellipsis_still_asks_what_to_recommend():
    answer, audit = recommend([], "多推荐一些")

    assert answer == "你想要哪方面的推荐？"
    assert audit == {"route": "clarification"}


def test_explicit_new_topic_does_not_inherit_previous_meal_topic():
    history = [("早餐想吃清淡一些，有什么推荐？", "南瓜小米粥。")]

    answer, audit = recommend(history, "换个话题，给我推荐几本科普书")

    assert answer is None
    assert audit is None
