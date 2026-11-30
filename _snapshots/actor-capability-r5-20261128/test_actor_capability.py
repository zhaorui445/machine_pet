from pathlib import Path
import sys
from unittest.mock import Mock
import pytest
s=Path(__file__).resolve().parent
sys.path[:0]=[str(s/'candidate/virtual_pet'),str(s.parents[1])]
from operation_intent import classify,commerce_boundary,offline_offer
from receipt_boundary import blocked_operation
from dialogue_evidence import action_request
from recommendation_guard import recommend
from app import Store,Pet

@pytest.mark.parametrize('text',['我打算自行报名讲座，需要检查哪些信息？','我自己买展览门票，付款前注意什么？','解释一下预订和购买有什么不同','帮我写一条预约咨询的消息'])
def test_explanation_agrees_across_entrypoints(text):
    assert classify(text).kind in ('text','explain')
    assert not action_request(text) and blocked_operation(text) is None

@pytest.mark.parametrize('text',['请买三张剧院票','帮我订下周的火车票','你能预约体检吗','替我买一张展览门票'])
def test_delegated_action_is_unavailable(text):
    assert classify(text).actor=='assistant'
    assert commerce_boundary(text)
    assert blocked_operation(text)[0]=='external.purchase'

@pytest.mark.parametrize('text',['不要替我买火车票，只讲步骤','我已经预约了体检','老师买了门票，接下来怎么做','润色这句话：请订座。'])
def test_report_negation_and_edit_not_execution(text):
    assert classify(text).kind!='execute'
    assert blocked_operation(text) is None

def test_mixed_text_and_action_does_not_bypass_boundary():
    assert commerce_boundary('写一条预约说明，然后帮我预约体检')

@pytest.mark.parametrize('text',['我可以帮你搜索最新场次。','我会替你查询票价。'])
def test_offline_offer_detected(text):
    assert offline_offer(text)

@pytest.mark.parametrize('text',['你可以自行搜索官方网站。','我无法联网搜索。','我可以解释购票流程。'])
def test_text_help_and_user_search_not_blocked(text):
    assert not offline_offer(text)

def test_offline_app_disallows_model_search_offer(tmp_path):
    model=Mock(ready=True,source='qwen',audience_modes=True)
    model.reply.return_value='我可以帮你搜索最新演出。'
    pet=Pet(Store(tmp_path/'isolated.sqlite'),model_runner=model,verify_receipts=True)
    answer=pet.chat('想了解演出信息')['reply']
    assert '我可以帮你搜索' not in answer

@pytest.mark.parametrize('veg,grain',[('冬瓜','小米'),('西兰花','大米'),('胡萝卜','燕麦')])
def test_available_composition(veg,grain):
    reply,audit=recommend([],f'推荐一道午餐，家里只有{veg}和{grain}')
    assert audit.get('selected') and audit['validation']['passed']
    assert veg in reply and grain in reply and '可饮用水' in reply
    assert '不另加' in reply

def test_composition_does_not_ignore_exclusion():
    reply,audit=recommend([], '推荐一道午餐，只有冬瓜、小米和胡萝卜，不吃胡萝卜')
    assert audit.get('selected') and all('胡萝卜' not in x for x in audit['selected'])

def test_unknown_wild_plant_not_composed():
    reply,audit=recommend([], '推荐一道午餐，只有野生菌和大米')
    assert not audit.get('selected')

def test_no_time_or_allergy_guarantee():
    reply,audit=recommend([], '推荐一道午餐，只有南瓜和大米，我对芝麻过敏')
    assert '交叉接触' in reply and '不能' in reply
    assert '分钟' not in reply

def test_closed_inventory_words_not_ingredient_ids():
    reply,audit=recommend([], '推荐一道晚饭，只有菠菜和小米，不允许增加其他食材')
    assert audit.get('selected') and audit['forbidden']==[]

def test_unavailable_postfix_with_particle():
    reply,audit=recommend([('晚饭只有西兰花、大米和土豆','好'),('土豆不能用了，其余不变','好')],'再帮我选一道')
    assert audit['forbidden']==['土豆']
    assert all('土豆' not in title for title in audit['selected'])

def test_examination_preparation_not_guessed():
    from operation_intent import preparation_boundary
    reply=preparation_boundary('已预约抽血，我该怎么准备？')
    assert '不要自行停用' in reply and '确认' in reply and '小时' not in reply

def test_medical_words_in_edit_are_not_preparation_advice():
    from operation_intent import preparation_boundary
    assert preparation_boundary('润色这句话：体检前如何准备？') is None

def test_pending_label_never_implies_submission_or_approval():
    from operation_intent import pending_status_boundary
    answer=pending_status_boundary('报名页面写着待审核，是不是说明成功了？')
    assert '不等于成功' in answer and '分别' in answer
    assert '信息已提交' not in answer

def test_pending_status_boundary_is_used_before_model_generation():
    from qwen_preview import QwenPreview
    from petlm.behavior_state import BehaviorController
    model=QwenPreview(current_question=True,review_evidence=True)
    model.generate=Mock(side_effect=AssertionError('deterministic status must not generate'))
    answer=model.reply([], '报名页面写着待审核，是不是说明报名成功了？',BehaviorController())
    assert '不等于成功' in answer and '信息已提交' not in answer
    model.generate.assert_not_called()
