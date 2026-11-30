import sys,json,hashlib
from pathlib import Path
root=Path(r'E:\机器');stage=Path(__file__).resolve().parent
phase=sys.argv[1];which=sys.argv[2] if len(sys.argv)>2 else 'development'
app=root/'virtual_pet' if phase.endswith('baseline') else stage/'candidate/virtual_pet'
sys.path[:0]=[str(app),str(root)]
from app import Pet,Store
from qwen_preview import QwenPreview
from public_search import PublicSearch
class LoggedPreview(QwenPreview):
 def reply(self, history, user, controller, *args, **kwargs):
  answer=super().reply(history,user,controller,*args,**kwargs)
  self.last_contract_audit={'request':getattr(controller,'request_contract_audit',None),'recommendation':getattr(controller,'recommendation_audit',None)}
  return answer
cases=json.loads((stage/(which+'-cases.json')).read_text(encoding='utf-8'))
out=stage/phase;out.mkdir(exist_ok=False);rows=[]
if which=='verification':
 seal=json.loads((stage/'verification-seal.json').read_text())
 assert all(hashlib.sha256((stage/p).read_bytes()).hexdigest()==h for p,h in seal.items())
for case in cases:
 model=LoggedPreview(check_latest=True,review_evidence=True,writing_candidate=True,source_candidate=True,grounded_writing=True,practical_followup=True,care_advice=True,care_revision=True,care_contract=True,causal_sentence=True,current_question=True)
 store=Store(out/(case['id']+'.sqlite'));store.update_settings({'name':'小满','style':case.get('style','adult')})
 for user,answer in case.get('history',[]):store.exchange(user,answer,'qwen')
 pet=Pet(store,model_runner=model,verify_receipts=True,review_pending_status=True,web_search=PublicSearch())
 result=pet.chat(case['user'])
 audit=getattr(model,'last_contract_audit',None)
 row={'audit':audit,'id':case['id'],'reply':result['reply'],'source':result['source'],'receipt':result.get('receipt')};rows.append(row)
 print(json.dumps(row,ensure_ascii=False),flush=True)
 (out/'results.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
if which=='verification':assert all(hashlib.sha256((stage/p).read_bytes()).hexdigest()==h for p,h in seal.items())
