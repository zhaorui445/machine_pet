from practical_followup import prerequisite_reply


def test_confirmed_latest_state_wins_in_both_directions():
    history = [("运动鞋还湿着。", "晾干后再放。"), ("检查过了，已经干透了。", "好。")]
    assert "可以收好了" in prerequisite_reply(history, "现在怎么收好？")
    history.append(("刚才沾到水，鞋面又有水珠。", "收到。"))
    assert "晾干" in prerequisite_reply(history, "现在怎么收好？")


def test_two_objects_or_an_uncertain_update_do_not_produce_a_storage_instruction():
    question = "现在怎么收好？"
    assert prerequisite_reply([("毛巾还湿，围巾已经干透。", "好。")], question) is None
    assert prerequisite_reply(
        [("这个保鲜盒还有水。", "好。"), ("可能已经晾干了。", "好。")],
        question,
    ) is None


def test_hot_tray_uses_a_heat_resistant_surface_first():
    answer = prerequisite_reply(
        [("刚出炉的烤盘很热，桌上有个塑料垫。", "再看一下。")],
        "什么时候能把烤盘放到塑料垫上？",
    )
    assert "冷却后" in answer and "耐热" in answer
