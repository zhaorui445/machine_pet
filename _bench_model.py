import json,time
from urllib.request import Request, build_opener, ProxyHandler
opener=build_opener(ProxyHandler({}))
url='http://127.0.0.1:8766/v1/chat/completions'
for i,msgs in enumerate([
 [{'role':'system','content':'你是中文助手。简短回答。'},{'role':'user','content':'你好，请用一句话回答。'}],
 [{'role':'system','content':'你是中文助手。简短回答。'},{'role':'user','content':'现在几点？'}],
 [{'role':'system','content':'你是中文助手。简短回答。'},{'role':'user','content':'请给我一个整理书桌的方法。'}],
]):
 d={'model':'xiaoman-qwen-preview','messages':msgs,'stream':False,'temperature':0,'max_tokens':64}
 t=time.perf_counter(); r=Request(url,data=json.dumps(d,ensure_ascii=False).encode(),headers={'Content-Type':'application/json'})
 with opener.open(r,timeout=120) as x: body=x.read()
 print(i,round((time.perf_counter()-t)*1000),len(body),json.loads(body)['choices'][0].get('finish_reason'))
