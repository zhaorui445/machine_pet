import sys,json
from pathlib import Path
root=Path(r'E:\机器');stage=root/'_snapshots/topic-followup-20261128'
phase=sys.argv[1];app=root/'virtual_pet' if phase=='baseline' else stage/'candidate/virtual_pet';sys.path[:0]=[str(app),str(root)]
from qwen_preview import QwenPreview
from petlm.behavior_state import BehaviorController
from reply_timing import capture
cases=[
 dict(id='dinner_after_books',history=[('想找入门天文书','可以看星空入门读物。'),('今晚吃什么？不吃辣。','可以试试青菜豆腐汤配米饭。')],user='来点推荐',memories=[]),
 dict(id='film_after_food',history=[('午饭想吃面','可以试试汤面。'),('今晚想看温馨的电影，不看恐怖片。','可以挑一部轻松的家庭电影。')],user='换几个看看',memories=[]),
 dict(id='walk_after_film',history=[('推荐喜剧电影','可以看看轻松喜剧。'),('周末想在附近散步，不去商场。','可以考虑公园或者河边步道。')],user='还有别的选择吗',memories=[]),
 dict(id='budget_update',history=[('帮我挑晚饭，一人吃，预算五十元，不吃辣。','可以考虑简餐。'),('预算改成二十元，其余不变。','好的。')],user='给几个具体的',memories=[]),
 dict(id='irrelevant_memory',history=[('晚饭想吃点热的，不吃海鲜。','可以考虑家常热菜。')],user='推荐两种吧',memories=['我平时喜欢天文学和科幻书']),
 dict(id='long_answer',history=[('早餐吃什么？我对花生过敏。','可以考虑家常早餐。'*400)],user='简单点推荐两个',memories=[]),
 dict(id='no_context',history=[],user='来点推荐',memories=['我喜欢天文学']),
]
out=stage/phase;out.mkdir(exist_ok=False);rows=[]
for c in cases:
 p=QwenPreview(check_latest=True,review_evidence=True,writing_candidate=True,source_candidate=True,grounded_writing=True,practical_followup=True,care_advice=True,care_revision=True,care_contract=True,causal_sentence=True,current_question=True)
 with capture(out/'timings.jsonl','development'):
  answer=p.reply(c['history'],c['user'],BehaviorController(),c['memories'],style='adult')
 row={'id':c['id'],'reply':answer};rows.append(row);print(json.dumps(row,ensure_ascii=False),flush=True)
 (out/'results.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
(stage/'development-cases.json').write_text(json.dumps(cases,ensure_ascii=False,indent=2),encoding='utf-8')
