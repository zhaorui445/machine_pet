import sys,json,time
from pathlib import Path
from types import SimpleNamespace
start=time.perf_counter(); root=Path(r'E:\机器'); stage=root/'_snapshots/speed-fix-20261128-2035';sys.path[:0]=[str(stage/'candidate'),str(root)]
import inference_cache
from petlm.train_r38_repair import PARENT,module
from petlm.evaluate_natural_chat_r38 import R1
from petlm.try_current_chat import load_generator
loader=module(PARENT/'run.py');loader.verify_protocol()
cached=inference_cache.load_model(loader,R1,root/'data/petlm/runtime/inference-cache/qwen3-4b-nf4-v1')
generate=load_generator(SimpleNamespace(load_model=lambda:cached));ready_seconds=time.perf_counter()-start
from transformers import AutoTokenizer
original_tokenizer=AutoTokenizer.from_pretrained(R1/'base',local_files_only=True)
# Compare the entire serialized tokenizer, rather than just six prompts.
a=json.loads(original_tokenizer.backend_tokenizer.to_str());b=json.loads(cached[1].backend_tokenizer.to_str())
identical=a==b and original_tokenizer.chat_template==cached[1].chat_template and original_tokenizer.special_tokens_map==cached[1].special_tokens_map
result=dict(fresh_process_ready_seconds=round(ready_seconds,3),tokenizer_backend_template_special_tokens_exactly_equal=identical,os_disk_cache_warm=True)
(stage/'fresh-cache-result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(result),flush=True)
assert identical
