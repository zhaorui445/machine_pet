from pathlib import Path
import sys,json,hashlib
root=Path(r'E:\机器');stage=root/'_snapshots/topic-followup-20261128';phase=sys.argv[1]
sys.path[:0]=[str(root/'virtual_pet' if phase=='verify-baseline' else stage/'candidate/virtual_pet'),str(root)]
from qwen_preview import QwenPreview
from petlm.behavior_state import BehaviorController
from reply_timing import capture
seal=json.loads((stage/'verification-seal.json').read_text())
assert all(hashlib.sha256((stage/p).read_bytes()).hexdigest()==h for p,h in seal.items())
rows=[];out=stage/phase;out.mkdir(exist_ok=False)
for case in json.loads((stage/'verification-cases.json').read_text(encoding='utf-8')):
 p=QwenPreview(check_latest=True,review_evidence=True,writing_candidate=True,source_candidate=True,grounded_writing=True,practical_followup=True,care_advice=True,care_revision=True,care_contract=True,causal_sentence=True,current_question=True)
 with capture(out/'timings.jsonl','verification'):
  answer=p.reply(case['history'],case['user'],BehaviorController(),case.get('memories',()),style='adult')
 row={'id':case['id'],'reply':answer};rows.append(row);print(json.dumps(row,ensure_ascii=False),flush=True)
 (out/'results.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
assert all(hashlib.sha256((stage/p).read_bytes()).hexdigest()==h for p,h in seal.items())
