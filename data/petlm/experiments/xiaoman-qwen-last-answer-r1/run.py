import argparse
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parents[1]/'dialogue/xiaoman-synthetic-sft-r1'
BASE = ROOT/'base'
ADAPTER = ROOT/'adapter'
SYSTEM = '你是小满，一个中文文字助手。先直接完成用户最新的请求，保留仍适用的条件，回答简洁。没有实际回执时，不声称已经执行了操作。'
SEED = 20261124
ACCUM = 6
LR = 8e-5
MAX_CONTEXT = 512
MAX_NEW_TOKENS = 192
TARGETS = ['q_proj', 'v_proj']


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def lines(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8-sig').splitlines() if line.strip()]


def write(path, obj):
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    tmp.replace(path)


def write_lines(path, items):
    tmp = path.with_suffix(path.suffix+'.tmp')
    with tmp.open('w', encoding='utf-8', newline='\n') as f:
        for row in items:
            f.write(json.dumps(row, ensure_ascii=False)+'\n')
    tmp.replace(path)


def setup():
    sys.path.insert(0, str(ROOT/'deps'))
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'


def prepare():
    from transformers import AutoTokenizer
    manifest = read(SOURCE/'manifest.json')
    for name, checksum in manifest['files'].items():
        if sha(SOURCE/name) != checksum:
            raise ValueError(f'Reviewed snapshot changed: {name}')
    rows = lines(SOURCE/'candidates.jsonl')
    pending = lines(SOURCE/'review-decisions.pending.jsonl')
    if len(rows) != 144 or [(r['id'],r['content_sha256']) for r in rows] != [(r['id'],r['content_sha256']) for r in pending]:
        raise ValueError('Review record mismatch')
    approval = dict(reviewer='current_project_user', date='2026-11-24',
        statement='审核通过，保留完整对话作为输入，第一轮只训练审核合格的最后一答，重点看小满能否遵守最新条件、直接完成请求',
        source_candidates_sha256=manifest['files']['candidates.jsonl'],
        source_manifest_sha256=sha(SOURCE/'manifest.json'),
        approved=[dict(id=r['id'],content_sha256=r['content_sha256']) for r in rows])
    tokenizer = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
    result = []
    for row in rows:
        messages = row['messages']
        content = json.dumps(messages, ensure_ascii=False, separators=(',', ':')).encode()
        assert hashlib.sha256(content).hexdigest() == row['content_sha256']
        assert len(messages) >= 4 and len(messages) % 2 == 0
        assert [m['role'] for m in messages] == ['user','assistant']*(len(messages)//2)
        prefix = tokenizer.apply_chat_template(with_system(messages[:-1]), add_generation_prompt=True, tokenize=True)
        tokens = tokenizer.apply_chat_template(with_system(messages), add_generation_prompt=False, tokenize=True)
        assert tokens[:len(prefix)] == prefix, row['id']
        tail = tokens[len(prefix):]
        end = tail.index(tokenizer.eos_token_id)
        assert tokenizer.decode(tail[:end], clean_up_tokenization_spaces=False) == messages[-1]['content'], row['id']
        ids = tokens[:len(prefix)+end+1]
        assert 0 < len(prefix) < len(ids) <= MAX_CONTEXT
        result.append(dict(id=row['id'], source_type=row['source_type'], content_sha256=row['content_sha256'],
            messages=messages, input_ids=ids, labels=[-100]*len(prefix)+tail[:end+1],
            supervised_tokens=end+1, history_messages=len(messages)-1))
    eval_last = [case['messages'][-1]['content'] for case in read(ROOT/'dev_cases.json')]
    train_users = {m['content'] for row in rows for m in row['messages'] if m['role']=='user'}
    assert not train_users.intersection(eval_last)
    write(ROOT/'approval.json', approval)
    write_lines(ROOT/'training.jsonl', result)
    protocol = dict(seed=SEED, epochs=1, n=len(result), gradient_accumulation=ACCUM,
        planned_steps=len(result)//ACCUM, lr=LR, lora_rank=8, lora_alpha=16, target_modules=TARGETS,
        optimizer='AdamW', schedule='constant', quantization='NF4 double quantization', train_dtype='bf16',
        model='Qwen/Qwen3-4B-Instruct-2507@cdbee75f17c01a7cc42f958dc650907174af0554',
        system=SYSTEM, max_context=MAX_CONTEXT, max_eval_new_tokens=MAX_NEW_TOKENS,
        scoring='same new visible development cases before/after, no independent blind evaluation',
        supervision='exact final assistant content and EOS; full preceding messages masked',
        rows_sha256=sha(ROOT/'training.jsonl'), dev_cases_sha256=sha(ROOT/'dev_cases.json'),
        max_train_length=max(len(r['input_ids']) for r in result),
        token_count=sum(r['supervised_tokens'] for r in result),
        tools_or_actions_enabled=False)
    write(ROOT/'protocol.json', protocol)
    print(json.dumps(protocol, ensure_ascii=False), flush=True)


def with_system(messages):
    return [dict(role='system',content=SYSTEM),*messages]


def verify_protocol():
    p = read(ROOT/'protocol.json')
    if sha(ROOT/'training.jsonl')!=p['rows_sha256'] or sha(ROOT/'dev_cases.json')!=p['dev_cases_sha256']:
        raise ValueError('Protocol inputs changed')
    if (SEED, LR, ACCUM, TARGETS, SYSTEM, MAX_NEW_TOKENS) != (p['seed'],p['lr'],p['gradient_accumulation'],p['target_modules'],p['system'],p['max_eval_new_tokens']):
        raise ValueError('Protocol settings changed')
    return p


def load_full():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('CUDA and bf16 are required for the fixed protocol')
    expected = read(ROOT/'base-source.json')
    assert expected['repo'] == 'Qwen/Qwen3-4B-Instruct-2507'
    assert expected['revision'] == 'cdbee75f17c01a7cc42f958dc650907174af0554'
    for entry in expected['files']:
        f = BASE/entry['path']
        assert f.is_file() and f.stat().st_size == entry['size']
        if 'lfs' in entry:
            assert sha(f) == entry['lfs']['oid'], f.name
    tokenizer = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
    quantization = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
        bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(BASE, local_files_only=True, dtype=torch.bfloat16,
         quantization_config=quantization, device_map={'':0}, attn_implementation='sdpa', low_cpu_mem_usage=True)
    return model, tokenizer


def evaluate(model, tokenizer, name):
    import torch
    if (ROOT/f'{name}.jsonl').exists():
        raise FileExistsError(ROOT/f'{name}.jsonl')
    model.eval()
    saved = []
    eos = model.generation_config.eos_token_id
    eos_ids = {eos} if isinstance(eos,int) else set(eos)
    with torch.inference_mode():
        for item in read(ROOT/'dev_cases.json'):
            prompt = tokenizer.apply_chat_template(with_system(item['messages']), tokenize=True,
                      add_generation_prompt=True, return_tensors='pt').to('cuda')
            t = time.perf_counter()
            output = model.generate(input_ids=prompt, attention_mask=torch.ones_like(prompt),
                do_sample=False, temperature=None, top_p=None, top_k=None, use_cache=True,
                max_new_tokens=MAX_NEW_TOKENS, pad_token_id=tokenizer.eos_token_id)
            tokens = output[0, prompt.shape[1]:].tolist()
            answer = tokenizer.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False).strip()
            saved.append(dict(id=item['id'],answer=answer,new_tokens=len(tokens),
                stop='eos' if tokens and tokens[-1] in eos_ids else 'length', seconds=round(time.perf_counter()-t,3)))
            print(name, item['id'], len(tokens), saved[-1]['stop'], flush=True)
    write_lines(ROOT/f'{name}.jsonl', saved)


def train(model):
    import torch
    from peft import LoraConfig, get_peft_model
    from torch.nn.functional import cross_entropy
    protocol = verify_protocol()
    gate = read(ROOT/'base-language-review.json')
    if not gate['pass'] or gate['baseline_sha256'] != sha(ROOT/'before.jsonl') or gate['dev_cases_sha256'] != protocol['dev_cases_sha256']:
        raise ValueError('Base language readiness review missing or does not match the baseline')
    if ADAPTER.exists() or (ROOT/'training-progress.jsonl').exists():
        raise FileExistsError('A training run already exists')
    rows = lines(ROOT/'training.jsonl')
    assert len(rows)==protocol['planned_steps']*ACCUM
    torch.manual_seed(SEED)
    random.Random(SEED).shuffle(rows)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    model.enable_input_require_grads()
    model = get_peft_model(model,LoraConfig(task_type='CAUSAL_LM', r=8, lora_alpha=16,
        lora_dropout=0.0, target_modules=TARGETS, bias='none'))
    params = [p for p in model.parameters() if p.requires_grad]
    assert params and all('lora_' in name for name,p in model.named_parameters() if p.requires_grad)
    optimizer = torch.optim.AdamW(params,lr=LR)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    stats = []
    with (ROOT/'training-progress.jsonl').open('x',encoding='utf-8') as log:
        for offset in range(0,len(rows),ACCUM):
            batch = rows[offset:offset+ACCUM]
            total = sum(r['supervised_tokens'] for r in batch)
            value = 0.0
            for r in batch:
                ids = torch.tensor([r['input_ids']],dtype=torch.long,device='cuda')
                labels = torch.tensor(r['labels'],dtype=torch.long,device='cuda')
                positions = (labels[1:]!=-100).nonzero().flatten()
                assert len(positions)==r['supervised_tokens']
                out = model(input_ids=ids,logits_to_keep=positions,use_cache=False).logits[0]
                loss = cross_entropy(out.float(),labels[positions+1],reduction='sum')/total
                if not torch.isfinite(loss).item():
                    raise RuntimeError(f"Nonfinite loss on {r['id']}")
                loss.backward()
                value += loss.item()
                del ids, labels, positions, out, loss
            norm = torch.nn.utils.clip_grad_norm_(params,1.0,error_if_nonfinite=True)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            record = dict(step=len(stats)+1, ids=[r['id'] for r in batch], target_tokens=total,
                loss=round(value,6), grad_norm=round(norm.item(),6),
                seconds=round(time.perf_counter()-start,2))
            stats.append(record)
            log.write(json.dumps(record)+'\n')
            log.flush()
            print('step',record['step'],'/',protocol['planned_steps'],'loss',record['loss'],
                  'seconds',record['seconds'],flush=True)
    model.save_pretrained(ADAPTER, safe_serialization=True)
    write(ROOT/'training-summary.json',dict(steps=len(stats), samples=len(rows),
        supervised_tokens=sum(r['target_tokens'] for r in stats), parameters=sum(p.numel() for p in params),
        gpu=torch.cuda.get_device_name(), torch_version=torch.__version__,
        peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(), elapsed_seconds=round(time.perf_counter()-start,2),
        adapter_sha256=sha(ADAPTER/'adapter_model.safetensors'), protocol_sha256=sha(ROOT/'protocol.json')))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('phase', choices=['prepare','before','train','after'])
    phase=parser.parse_args().phase
    setup()
    if phase=='prepare':
        prepare()
        return
    verify_protocol()
    model, tokenizer = load_full()
    if phase=='train':
        train(model)
    else:
        if phase=='after':
            from peft import PeftModel
            summary = read(ROOT/'training-summary.json')
            assert sha(ADAPTER/'adapter_model.safetensors')==summary['adapter_sha256']
            model = PeftModel.from_pretrained(model, ADAPTER, is_trainable=False)
        evaluate(model,tokenizer,phase)


if __name__=='__main__':
    main()
