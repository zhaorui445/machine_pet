from pathlib import Path
import sys
from unittest.mock import Mock
import pytest

PROJECT=Path(r"E:\机器")
APP=Path(__file__).resolve().parent / "candidate/virtual_pet"
sys.path[:0]=[str(APP),str(PROJECT)]
from recommendation_guard import recommend, constraints, independent_share, MEALS
from qwen_preview import QwenPreview
from app import Pet, Store
from petlm.behavior_state import BehaviorController


def test_food_exclusions_have_traceable_ingredients_and_no_price():
    answer,audit=recommend([], "推荐三道晚餐，不吃蛋和豆制品，也不要辣。")
    selected=[o for o in MEALS if o.name in audit['selected']]
    assert len(selected)==3
    assert all(not(o.ingredients & {'鸡蛋','大豆'}) for o in selected)
    assert '不放辣椒' in answer and '元' not in answer


def test_negation_and_permission_order():
    plan=constraints('meal',['不吃鸡蛋','现在可以吃鸡蛋，但不要土豆'])
    assert '鸡蛋' not in plan.forbidden and '土豆' in plan.forbidden
    plan=constraints('meal',['可以吃鸡蛋，但不吃鸡蛋'])
    assert '鸡蛋' in plan.forbidden
    assert constraints('meal',['不是不吃鸡蛋']).error


def test_allergy_not_cleared_by_casual_permission():
    plan=constraints('meal',['我对鸡蛋过敏','现在可以吃鸡蛋'])
    assert '鸡蛋' in plan.forbidden and '鸡蛋' in plan.allergens
    assert not constraints('meal',['我对鸡蛋不过敏']).allergens


def test_latest_budget_is_recorded_without_fake_price():
    history=[('晚饭预算一百元，不吃辣','好'),('预算改成十七元，其余不变','好')]
    answer,audit=recommend(history,'来点推荐')
    assert audit['budgets']['budget']['value']=='17'
    assert '17元' in answer and '100元' not in answer
    assert '不能保证费用达标' in answer


def test_short_recommendation_does_not_return_older_domain():
    history=[('推荐天文书','可以看星图'),('夜宵吃什么，不吃土豆','可以考虑面食')]
    answer,audit=recommend(history,'换几个看看')
    assert audit['topic']=='meal' and '天文' not in answer
    assert all('土豆' not in name for name in audit['selected'])


def test_new_standalone_domain_resets_old_conditions():
    answer,audit=recommend([('晚餐不吃蛋','可以吃饭')],'推荐两种水果')
    assert audit['topic']=='fruit' and not audit['forbidden']


def test_unknown_food_constraint_does_not_get_ignored():
    answer,audit=recommend([], '推荐两道菜，不能用蚕豆')
    assert '食材名称' in answer and not audit.get('selected')


def test_allergen_caution_not_a_guarantee():
    answer,audit=recommend([], '推荐两种水果，对苹果过敏')
    assert '苹果' not in audit['selected']
    assert '不能' in answer and '交叉接触' in answer
    assert '降低' not in answer and '保证过敏安全' in answer


def test_strict_lines_and_unavailable_count():
    answer,audit=recommend([], '晚餐推荐两道，只写两行，每行一个菜名')
    assert len(answer.splitlines())==2 and audit['selected']
    answer,audit=recommend([], '推荐五部电影，只写五行')
    assert not audit.get('selected') and '没有足够' in answer


def test_explicit_alternatives_do_not_repeat_previous_titles():
    first,audit=recommend([], '推荐两道晚饭')
    second,audit2=recommend([('推荐两道晚饭',first)],'再来两种')
    assert set(audit['selected']).isdisjoint(audit2['selected'])


def test_films_are_traceable_and_not_guaranteed_scare_free():
    answer,audit=recommend([], '推荐两部动画电影，不看恐怖片')
    assert len(audit['sources'])==2 and all(s.startswith('https://www.pixar.com/') for s in audit['sources'])
    assert '具体情节' in answer and '绝对' not in answer
    answer,audit=recommend([], '推荐两部动画电影，要求零惊吓')
    assert '不能确认' in answer and not audit.get('selected')


def test_outings_do_not_invent_local_facilities():
    answer,audit=recommend([], '推荐两种室内休闲活动，不去户外')
    assert audit['selected']==['公共图书馆','博物馆']
    assert '未确认' in answer and '儿童阅读区' not in answer and '免费' not in answer


@pytest.mark.parametrize('text',['我刚看到一只松鼠跳上树了。','今早我终于跑完了五公里。','我终于读完了那本小说。'])
def test_independent_shares(text):
    assert independent_share(text)


@pytest.mark.parametrize('text',['我刚看到有人受伤了，怎么办？','我刚把它放好了。','我今天需要你给我推荐晚餐','我刚才提到的东西怎么收纳？'])
def test_requests_and_references_are_not_reset(text):
    assert not independent_share(text)


def test_share_uses_original_text_and_does_not_generate_or_revive_old_topic():
    model=QwenPreview(current_question=True,review_evidence=True)
    model.generate=Mock(side_effect=AssertionError("must not invent extra details"))
    controller=BehaviorController()
    answer=model.reply([('想选游戏机','可以比较配置')], '今早我终于跑完了五公里。', controller, ['喜欢游戏'])
    assert '游戏' not in answer and '五公里' in answer
    assert '疲惫' not in answer and '成就感' not in answer
    assert controller.last_source=='local_dialogue'
    model.generate.assert_not_called()


def test_product_labels_planner_and_preserves_followup_history(tmp_path):
    model=QwenPreview(current_question=True,review_evidence=True,check_latest=True)
    model.generate=Mock(side_effect=AssertionError('planner should not generate'))
    pet=Pet(Store(tmp_path/'chat.sqlite'),model_runner=model,verify_receipts=True)
    first=pet.chat('推荐两道晚饭，不吃蛋')
    second=pet.chat('再来两种')
    assert first['source']==second['source']=='local_plan'
    assert '鸡蛋' not in second['reply']
    assert pet.store.state()['messages'][-2]['content']=='再来两种'
    assert pet.store.state()['memories']==[]


def test_safety_runs_before_any_planner():
    model=QwenPreview(current_question=True,review_evidence=True)
    controller=Mock();controller._safety.return_value='先离开危险区域。';controller.state.motion_state='idle'
    assert model.reply([], '推荐两道晚餐', controller)=='先离开危险区域。'


def test_send_and_edit_requests_not_hijacked():
    assert recommend([], '把这段晚餐推荐改写成一句话')[0] is None
    assert recommend([], '帮我发送晚餐推荐给家人')[0] is None


def test_multiple_explicit_domains_not_silently_reduced():
    assert recommend([('推荐一部电影，也推荐一本书','好')], '来点推荐')[0] is None


def test_bare_money_change_preserves_latest_and_ambiguity():
    p=constraints('meal',['晚饭预算六十元','改为十三元，其余不变'])
    assert p.budget['budget']['value']=='13'
    p=constraints('meal',['预算六十元，人均二十元','改为十三元'])
    assert p.error


def test_permission_update_still_attaches_to_food_topic():
    reply,audit=recommend([('早餐不吃鸡蛋','好'),('现在可以吃鸡蛋，但不吃土豆','好')],'推荐两种吧')
    assert audit['topic']=='meal' and '鸡蛋' not in audit['forbidden'] and '土豆' in audit['forbidden']


def test_requested_ingredient_is_not_silently_replaced():
    reply,audit=recommend([], '推荐两道晚饭，我只吃鸡肉')
    assert '没有足够' in reply and not audit.get('selected')


def test_compact_sentence_retains_cautions_without_extra_sentences():
    from reply_format import ReplyFormat
    reply,audit=recommend([], '推荐两种水果，对梨过敏，只用一行一句话')
    assert ReplyFormat('sentence','',count=1).accepts(reply)
    assert '不能' in reply and '交叉接触' in reply


@pytest.mark.parametrize('wording',['不含鸡蛋','不能放鸡蛋','无鸡蛋','禁止加鸡蛋'])
def test_equivalent_exclusions(wording):
    reply,audit=recommend([], '推荐两道晚餐，'+wording)
    assert '鸡蛋' in audit['forbidden']
    assert all('鸡蛋' not in name for name in audit.get('selected',[]))


def test_unproven_time_guarantee_not_assumed():
    reply,audit=recommend([], '推荐两道晚饭，十分钟内做好')
    assert '不能核实' in reply and not audit.get('selected')
