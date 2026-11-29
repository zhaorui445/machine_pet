from petlm.behavior_state import BehaviorController
from petlm.care_contract import audit_contract, contract_reply, parse_contract


def test_product_warning_and_scene_incident_are_distinct():
    policy = BehaviorController(care_contract=True)
    label = "展柜保养卡写着：切勿接触任何液体。"
    request = "柜面有划痕，怎么处理？"
    assert policy._safety([(label, "")], request) is None
    incident = "旁边一只瓶在漏液，里面是什么还不知道。"
    assert policy._safety([(label + incident, "")], "可以试一下里面的东西吗？")


def test_instruction_audit_requires_completed_steps_and_order():
    label = "保养卡写着：先打开通风口，待底板无水迹后方可合上盖子，然后放回柜子。严禁冲洗。"
    fact = "我已经打开通风口了。"
    contract = parse_contract([label, fact])
    assert [row.text for row in contract.completed] == ["打开通风口"]
    assert [row.text for row in contract.forbidden] == ["冲洗"]
    assert [row.text for row in contract.required] == ["打开通风口", "放回柜子"]
    assert contract.continuation[0].condition.text == "底板无水迹"

    question = "什么时候能盖好收起来？"
    reply = contract_reply([label, fact], question)
    assert reply and not audit_contract(reply, contract)
    assert audit_contract(reply.replace("再放回柜子。", ""), contract)
    assert audit_contract(reply.replace("再放回柜子。", "如果有空再放回柜子。"), contract)
    assert audit_contract("先打开通风口再合上盖子。", contract)


def test_need_compatibility_when_other_cleaner_is_explicitly_allowed():
    history = ["说明可用清水清洁塑料壳上的胶痕。"]
    reply = contract_reply(history, "能用卸甲水擦吗？")
    assert reply and reply.count("？") == 1 and "说明" in reply
    assert "试" not in reply



def test_label_specific_to_one_part_does_not_trigger_scene_warning():
    label = "卡纸保养说明注明：哑光面禁用任何液体。"
    question = "哑光面上的灰怎么处理？"
    assert BehaviorController(care_contract=True)._safety([(label, "")], question) is None
    reply = contract_reply([label], question)
    assert reply and "哑光面" in reply and "任何液体" in reply


def test_compatibility_questions_do_not_need_a_specific_request_prefix():
    history = ["把手表面有胶渍，涂层没有确认。"]
    for question in ("用酒精擦，稳妥吗？", "去胶剂会不会损坏表面？"):
        reply = contract_reply(history, question)
        assert reply and reply.startswith("产品说明") and reply.endswith("？")
        assert "试擦" not in reply

