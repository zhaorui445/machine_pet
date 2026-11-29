from household_advice import advice_for, issue


def test_unread_label_requires_clarification_but_a_new_instruction_supersedes_it():
    earlier = "地贴上的清洁说明没看清。"
    request = "可以直接用清洁剂吗？"
    assert advice_for([earlier], request).clarification
    restored = advice_for([earlier, "刚确认说明写着，只能用干布擦。"], request)
    assert restored is not None and not restored.clarification and not restored.needs_product_info


def test_wait_time_can_be_restated_but_not_invented():
    advice = advice_for(["涂层说明说两遍至少隔四小时。"], "现在能不能再刷？")
    assert issue("至少隔4小时。", advice) is None
    assert issue("等六小时。", advice)


def test_referenced_item_keeps_the_ordinary_followup_route():
    assert advice_for(["毛巾还湿，围巾已经干透。"], "干的那件怎么收好？") is None
