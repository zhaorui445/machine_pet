from pathlib import Path
import sys,json
ROOT=Path(r'E:\机器');STAGE=ROOT/'_snapshots/reply-timing-20261128'
sys.path[:0]=[str(STAGE/'candidate/virtual_pet'),str(ROOT)]
from app import Pet,Store
from qwen_preview import QwenPreview
from public_search import PublicSearch
phase=sys.argv[1]
out=STAGE/phase;out.mkdir(exist_ok=False)
cases=[('clock','现在几点？',False),('share','我刚把阳台上的书整理好了。',False),('steps','想用十分钟收拾书桌，请给我三个具体步骤。',False),('sentence','用一句话解释为什么玻璃杯外侧会出现水珠。',False),('search','上网查一下 GitHub CPython 开源仓库资料',True)]
rows=[]
for ident,text,online in cases:
 store=Store(out/(ident+'.sqlite'));store.update_settings({'style':'adult','name':'小满','online':online})
 model=QwenPreview(check_latest=True,review_evidence=True,writing_candidate=True,source_candidate=True,grounded_writing=True,practical_followup=True,care_advice=True,care_revision=True,care_contract=True,causal_sentence=True,current_question=True,monitor_readiness=True)
 pet=Pet(store,model_runner=model,verify_receipts=True,review_pending_status=True,web_search=PublicSearch())
 result=pet.chat(text)
 trace=json.loads((out/'reply-timings.jsonl').read_text(encoding='utf-8').splitlines()[-1])
 row={'case':ident,'reply':result['reply'],'timing':trace};rows.append(row)
 print(json.dumps(row,ensure_ascii=False),flush=True)
 (out/'results.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
