import json, time, sys, importlib.util
from pathlib import Path
ROOT=Path(r'E:\机器'); sys.path.insert(0,str(ROOT))
from petlm.try_current_chat import load_generator
from petlm.train_r38_repair import PARENT,module
import torch
out=ROOT/'_snapshots/speed-fix-20261128-2035'
loader=module(PARENT/'run.py'); loader.verify_protocol()
default=torch.get_num_threads()
print('threads',default,'free_gpu',torch.cuda.mem_get_info(),flush=True)
# The trial remains separate from the active model process.
torch.set_num_threads(2)
t=time.perf_counter(); generate=load_generator(loader)
print('loaded',time.perf_counter()-t,flush=True)
cases=[[
 {'role':'system','content':'你是中文助手。简短回答。'},
 {'role':'user','content':'请给我一个整理书桌的方法。'}], [
 {'role':'system','content':'你是小满。按用户给出的条件简洁回答，不虚构执行结果。'},
 {'role':'user','content':'我只有十分钟，想整理书桌，书本保留在桌上。请给两个步骤。'}]]
rows=[]
for threads in [default,2,1,2,default]:
 torch.set_num_threads(threads)
 for i,messages in enumerate(cases):
  torch.cuda.synchronize(); t=time.perf_counter()
  answer,stop=generate(messages,64)
  torch.cuda.synchronize()
  row=dict(threads=threads,case=i,seconds=round(time.perf_counter()-t,3),answer=answer,stop=stop)
  rows.append(row); print(json.dumps(row,ensure_ascii=False),flush=True)
  (out/'thread-benchmark.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
