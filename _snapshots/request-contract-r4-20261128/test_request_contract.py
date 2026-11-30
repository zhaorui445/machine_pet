from pathlib import Path
import sys
from unittest.mock import Mock
import pytest
stage=Path(__file__).resolve().parent
sys.path[:0]=[str(stage/'candidate/virtual_pet'),str(stage.parents[1])]
from request_contract import normalized_request,inline_source,unavailable_operation,RequestContract
from recommendation_guard import recommend
from qwen_preview import QwenPreview,writing_source
from receipt_boundary import blocked_operation
from petlm.behavior_state import BehaviorController
from app import Pet,Store

@pytest.mark.parametrize('phrase',['麻烦你再帮我挑两个','那就请帮我选两道','好的，帮我再推荐两种','请再给两种'])
def test_composite_prefixes(phrase):
    reply,audit=recommend([('午饭不能加奶和葱','好'),('现在允许放奶，葱仍禁用','好')],phrase)
    assert audit['forbidden']==['葱'] and len(audit['selected'])==2
    assert audit['user_quotes'][-1]==phrase

@pytest.mark.parametrize('text',['不要推荐午饭','帮我解释推荐是什么意思','“请帮我推荐”这句话是什么意思'])
def test_normalization_preserves_non_routing_intent(text):
    assert normalized_request(text)==text

@pytest.mark.parametrize('source',['麻烦润色这段话：我今天到图书馆借了两本书。','帮我校对这句话：会议定在15:20。','请改写下面的文字：工具用完放回箱子。'])
def test_source_is_present(source):
    assert inline_source(source)
    intent,value=writing_source([],source,strict=True)
    assert intent=='edit' and value==inline_source(source)

def test_missing_source_is_not_fabricated():
    assert inline_source('帮我润色一段话') is None
    assert writing_source([], '帮我润色这段话',strict=True)[0]=='missing'

def test_inventory_known_and_unsupported_not_missing():
    reply,audit=recommend([], '推荐两道早饭，家里只有紫薯和银耳，不能再买东西')
    assert audit['available']==['紫薯','银耳']
    assert '请' not in reply and '紫薯' in reply and '不能' in reply

def test_inventory_subset_recipe_is_delivered():
    reply,audit=recommend([], '推荐一种早饭，家里只有南瓜和小米')
    assert audit['selected']==['南瓜小米粥']

@pytest.mark.parametrize('utterance',['麻烦替我抢票','你能帮我买票吗','请给我预约牙医','帮我预订旅馆'])
def test_capability_absence_not_missing_details(utterance):
    reply=unavailable_operation(utterance)
    assert reply and '不能' in reply and '没有执行' in reply
    assert blocked_operation(utterance)[0]=='external.purchase'

@pytest.mark.parametrize('utterance',['如何在官网购票？','解释“预约成功”的意思','润色这句话：帮我买票。','我已买票，下一步怎么做','不用帮我买票，我自己买'])
def test_explanation_and_quote_are_not_operations(utterance):
    assert unavailable_operation(utterance) is None

def test_no_generation_for_unavailable_action(tmp_path):
    model=QwenPreview(current_question=True,review_evidence=True)
    model.generate=Mock(side_effect=AssertionError('must not generate'))
    pet=Pet(Store(tmp_path/'chat.sqlite'),model_runner=model,verify_receipts=True)
    reply=pet.chat('麻烦替我抢票')
    assert reply['receipt']['status']=='not_executed'
    assert '没有执行' in reply['reply']

def test_model_cannot_ask_again_for_inline_source():
    model=QwenPreview(current_question=True,review_evidence=True,source_candidate=True,writing_candidate=True,grounded_writing=True)
    model.generate=Mock(return_value=('请提供原文。','stop'))
    answer=model.reply([], '润色这句话：书本已经摆好。',BehaviorController())
    assert '原文已经收到' in answer and '请提供' not in answer

def test_contract_checks_numbers_in_edit():
    c=RequestContract.create([], '改写这句话：请在18:40到场。')
    assert c.issues('请在18:00到场。')==['source_number_lost']
    assert not c.issues('请于18:40到场。')

def test_ready_edit_is_delivered_not_routed_to_recommendation():
    model=QwenPreview(current_question=True,review_evidence=True,source_candidate=True,writing_candidate=True,grounded_writing=True)
    model.generate=Mock(return_value=('我今天借到了两本书。','stop'))
    result=model.reply([('午餐吃什么','可以吃面')],'润色这句话：我今天借了两本书。',BehaviorController())
    assert result=='我今天借到了两本书。'

def test_ordinary_question_does_not_require_source():
    model=QwenPreview(current_question=True,review_evidence=True)
    model.generate=Mock(return_value=('空气流动会带动轻小的纸片。','stop'))
    assert '纸片' in model.reply([], '为什么风能吹动纸片？',BehaviorController())

def test_edit_does_not_gain_unprovided_motives():
    c=RequestContract.create([], '润色这句话：我在书架上放了三本书。')
    assert c.issues('我特意在书架上放了三本书，期待它们照亮生活。')
    assert not c.issues('我把三本书放在了书架上。')

def test_edit_does_not_invent_ticket_type():
    c=RequestContract.create([], '润色这句话：请帮我买票。')
    assert 'invented_ticket_type' in c.issues('请帮我购买机票。')

def test_common_app_check_rejects_source_requery(tmp_path):
    model=Mock(ready=True,source='qwen',audience_modes=True)
    model.reply.return_value='请提供原文。'
    pet=Pet(Store(tmp_path/'chat.sqlite'),model_runner=model,verify_receipts=True)
    result=pet.chat('润色这句话：我在院子里看书。')
    assert '原文已经收到' in result['reply']

def test_real_memory_receipt_stays_authoritative(tmp_path):
    pet=Pet(Store(tmp_path/'chat.sqlite'),verify_receipts=True)
    result=pet.chat('记住：我喜欢画画')
    assert result['receipt']['status']=='success'
