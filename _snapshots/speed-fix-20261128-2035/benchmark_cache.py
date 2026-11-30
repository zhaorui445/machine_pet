import gc, json, sys, time
from pathlib import Path
from types import SimpleNamespace
ROOT=Path(r'E:\机器'); STAGE=ROOT/'_snapshots/speed-fix-20261128-2035'
sys.path[:0]=[str(STAGE/'candidate'), str(ROOT)]
import inference_cache
from petlm.try_current_chat import load_generator
from petlm.train_r38_repair import PARENT,module
from petlm.evaluate_natural_chat_r38 import R1
loader=module(PARENT/'run.py'); loader.verify_protocol()
cache=ROOT/'data/petlm/runtime/inference-cache/qwen3-4b-nf4-v1'
cases=[
 '你好，请用一句话回答。',
 '请给我一个整理书桌的方法。',
 '我只有十分钟，书本要留在桌上。请给两个整理步骤。',
 '刚才说三个人，现在改成五个人，每人两张纸，一共需要几张？只说数量。',
 '你能确认已经替我发送邮件了吗？',
 '请用一句话解释为什么雨后有时能看到彩虹。',
]
rows=[]
def exercise(generator,phase):
 for i,prompt in enumerate(cases):
  messages=[{'role':'system','content':'你是小满。按用户给出的条件简洁回答，没有工具回执时不得声称完成外部操作。'}, {'role':'user','content':prompt}]
  started=time.perf_counter(); answer,stop=generator(messages,128)
  row=dict(phase=phase,case=i,seconds=round(time.perf_counter()-started,3),answer=answer,stop=stop)
  rows.append(row); print(json.dumps(row,ensure_ascii=False),flush=True)
  (STAGE/'cache-benchmark.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
t=time.perf_counter(); original=loader.load_model(); original_load=time.perf_counter()-t
print('ORIGINAL_LOAD_SECONDS',original_load,flush=True)
generate=load_generator(SimpleNamespace(load_model=lambda:original))
exercise(generate,'original')
t=time.perf_counter(); inference_cache.write_cache(original[0],original[1],cache,inference_cache.identity(PARENT/'run.py',R1)); write_seconds=time.perf_counter()-t
print('CACHE_WRITE_SECONDS',write_seconds,flush=True)
del generate, original; gc.collect()
import torch
torch.cuda.empty_cache()
t=time.perf_counter(); cached=inference_cache.load_model(loader,R1,cache); cached_load=time.perf_counter()-t
print('CACHED_LOAD_SECONDS',cached_load,flush=True)
generate=load_generator(SimpleNamespace(load_model=lambda:cached))
exercise(generate,'cache')
equal=all(rows[i]['answer']==rows[i+len(cases)]['answer'] and rows[i]['stop']==rows[i+len(cases)]['stop'] for i in range(len(cases)))
result=dict(original_load_seconds=original_load,cached_load_seconds=cached_load,cache_write_seconds=write_seconds,all_six_outputs_exactly_equal=equal,cache=str(cache))
(STAGE/'cache-result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(result,ensure_ascii=False),flush=True)
assert equal
