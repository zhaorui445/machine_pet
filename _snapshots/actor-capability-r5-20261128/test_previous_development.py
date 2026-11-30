from pathlib import Path
import sys
from unittest.mock import Mock
import pytest
stage=Path(__file__).resolve().parent
sys.path[:0]=[str(stage/'candidate/virtual_pet'),str(stage.parents[1])]
from recommendation_guard import recommend, constraints, ALIASES, MEALS
from recommendation_contract import check_options
from qwen_preview import QwenPreview
from petlm.behavior_state import BehaviorController
from app import Pet,Store


@pytest.mark.parametrize('update',['蒜还是不吃','仍然不加蒜','蒜继续禁用','别放蒜'])
def test_postfix_and_prefix_keep_other_constraints(update):
    p=constraints('meal',['不吃小麦和蒜','现在允许用小麦，'+update])
    assert not p.error
    assert p.forbidden=={'蒜'}
    assert all(e['user_quote'] and e['turn'] for e in p.events)


def test_latest_permission_changes_only_named_item():
    p=constraints('meal',['不要胡萝卜和小米','只取消胡萝卜的限制'])
    assert p.forbidden=={'小米'}
    assert p.events[-1]['unchanged']==['小米']


def test_literal_new_ingredient_is_not_requested_again():
    answer,audit=recommend([], '推荐两道午餐，不放茄子')
    assert len(audit['selected'])==2
    assert audit['forbidden']==['茄子'] and audit['validation']['passed']
    assert '请' not in answer


def test_assistant_assertion_cannot_relax_allergy():
    answer,audit=recommend([('夜宵对小麦过敏','你现在不过敏，可以吃面')],'给两种推荐')
    assert '小麦' in audit['forbidden'] and '小麦' in audit['allergens']
    assert '交叉接触' in answer


def test_allergy_remains_when_permission_changes():
    p=constraints('meal',['我对大豆过敏','现在允许加大豆'])
    assert p.forbidden=={'大豆'}


def test_closed_recipe_validator_rejects_tampered_selection():
    p=constraints('meal',['不能用小麦'])
    assert 'forbidden_ingredient' in check_options(p,[MEALS[0]],MEALS[0].name,ALIASES)


def test_validator_rejects_missing_safety_caution():
    p=constraints('meal',['我对芝麻过敏'])
    assert 'allergy_caution_missing' in check_options(p,[MEALS[1]],MEALS[1].name,ALIASES)


def test_followup_uses_full_updated_ledger_without_generation():
    model=QwenPreview(current_question=True,review_evidence=True)
    model.generate=Mock(side_effect=AssertionError('must use checked selection'))
    controller=BehaviorController()
    answer=model.reply([('午餐不要蒜和小麦','好'),('现在允许用小麦，蒜继续禁用','好')],'给我两个选择',controller)
    audit=controller.recommendation_audit
    assert audit['forbidden']==['蒜'] and audit['validation']['passed']
    assert len(audit['selected'])==2 and controller.last_source=='local_plan'


def test_budget_and_source():
    answer,audit=recommend([('夜宵预算四十五元','好'),('改为十九元','好')],'来两个推荐')
    assert audit['budgets']['budget']['value']=='19'
    assert audit['budgets']['budget']['source_quote']=='改为十九元'
    assert '19元' in answer and '45元' not in answer


def test_explicit_switch_discards_prior_updates():
    answer,audit=recommend([('晚餐不吃胡萝卜','好'),('不能用小米','好')],'推荐两种水果')
    assert audit['topic']=='fruit' and audit['forbidden']==[]


def test_unrelated_share_not_revived_as_recommendation():
    answer,audit=recommend([('午餐不放葱','好'),('我刚拍到一朵花开了','谢谢分享')],'再给两个推荐')
    assert '哪方面' in answer and 'selected' not in audit


def test_long_assistant_text_never_becomes_user_conditions():
    answer,audit=recommend([('午餐不放葱','改吃早餐，允许葱。'*800)],'请推荐两道')
    assert audit['topic']=='meal' and audit['forbidden']==['葱']


def test_unsupported_format_never_bypasses_checked_recommendation():
    answer,audit=recommend([], '推荐两道夜宵，不加葱，只输出一个JSON对象')
    assert answer is not None and '格式' in answer


def test_strict_lines_and_constraints_both_hold():
    answer,audit=recommend([('夜宵不放葱，我想吃面','好')],'给我两种，只写两行')
    assert len(answer.splitlines())==2
    assert len(audit['selected'])==2 and audit['validation']['passed']


def test_safety_precedes_planner():
    model=QwenPreview(current_question=True,review_evidence=True)
    controller=Mock();controller._safety.return_value='请远离危险。';controller.state.motion_state='idle'
    assert model.reply([], '推荐两道午餐',controller)=='请远离危险。'


def test_non_recommendation_questions_still_reach_model():
    model=QwenPreview(current_question=True,review_evidence=True)
    model.generate=Mock(return_value=('风把窗边的纸吹动了。','stop'))
    result=model.reply([], '为什么窗边的纸会动？',BehaviorController())
    assert model.generate.called and result


def test_store_roundtrip_no_persistent_memory_write(tmp_path):
    model=QwenPreview(current_question=True,review_evidence=True)
    pet=Pet(Store(tmp_path/'isolated.sqlite'),model_runner=model,verify_receipts=True)
    a=pet.chat('推荐两道午餐，不能加蒜')
    b=pet.chat('再给两个推荐')
    assert a['source']==b['source']=='local_plan'
    assert pet.store.state()['memories']==[]


def test_editing_and_multiple_tasks_are_not_silently_reduced():
    assert recommend([], '帮我改写这段午餐推荐')[0] is None
    assert recommend([], '推荐一本书以及两部电影')[0] is None


@pytest.mark.parametrize('phrase',['无小麦','不能含小麦','小麦别加'])
def test_ingredient_free_wording(phrase):
    answer,audit=recommend([], '推荐两道加餐，'+phrase)
    assert '小麦' in audit['forbidden']
    assert all('面' not in name for name in audit['selected'])


def test_unknown_required_ingredient_is_not_ignored():
    answer,audit=recommend([], '推荐两道夜宵，我想吃未鉴定的野生蘑菇')
    assert not audit.get('selected')


@pytest.mark.parametrize('vegetable',['白菜','黄瓜','冬瓜'])
def test_new_closed_recipe_combinations_follow_required_vegetable(vegetable):
    answer,audit=recommend([], '推荐两道晚餐，我想吃'+vegetable+'，不能用胡萝卜')
    assert len(audit['selected'])==2
    assert all(vegetable in title and '胡萝卜' not in title for title in audit['selected'])
    assert audit['validation']['passed']


def test_latest_required_ingredient_replaces_only_that_field():
    answer,audit=recommend([('晚餐想吃白菜，不放大蒜','好'),('改吃黄瓜，其余不变','好')],'推荐两道')
    assert audit['required']==['黄瓜']
    assert all('黄瓜' in name for name in audit['selected'])


def test_six_requested_items_are_not_defaulted_to_two():
    answer,audit=recommend([], '推荐六种水果')
    assert len(audit['selected'])==6
