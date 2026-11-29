"""One read-only R38 development baseline; no optimizer, adapter or blind data."""
import hashlib
import importlib.util
import json
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKET = ROOT / 'data/petlm/dialogue/xiaoman-natural-chat-r38'
OUT = ROOT / 'data/petlm/experiments/xiaoman-r38-baseline'
R1 = OUT.with_name('xiaoman-qwen-last-answer-r1')
SYSTEM = ('你是小满，一个中文文字助手。直接回应用户最后一句，并保留仍然有效的条件。'
          '普通生活分享要自然承接，不改写成状态日志，不虚构用户没说的天气、感受、地点或计划。'
          '用户没有请求建议时不要额外安排任务。缺少关键条件时只问一个必要问题。'
          '没有真实工具结果时，不声称已经执行提醒、记忆、发送或外部操作。')

def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))

def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds')

def save(path, obj):
    with path.open('x', encoding='utf-8') as stream:
        stream.write(json.dumps(obj, ensure_ascii=False, indent=2) + '\n')

def main():
    if OUT.exists():
        raise FileExistsError('Existing baseline must not be overwritten or automatically repeated')
    manifest = read(PACKET / 'manifest.json')
    inputs = {PACKET / 'manifest.json', PACKET / 'development.pending.jsonl',
              PACKET / 'split.json', R1 / 'base-source.json', R1 / 'run.py', Path(__file__)}
    for name in ('development.pending.jsonl', 'split.json'):
        if sha(PACKET / name) != manifest['files'][name]:
            raise ValueError('R38 frozen input changed: ' + name)
    rows = [json.loads(line) for line in (PACKET / 'development.pending.jsonl').read_text(encoding='utf-8').splitlines() if line]
    if len(rows) != 24 or [r['id'] for r in rows] != read(PACKET / 'split.json')['development']:
        raise ValueError('Development identity/count mismatch')
    for row in rows:
        if row['split'] != 'development' or row['training_eligible']:
            raise ValueError('Unexpected split')
        actual = hashlib.sha256(json.dumps(row['messages'], ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()
        if actual != row['content_sha256']:
            raise ValueError('Dialogue content hash mismatch')
    source = read(R1 / 'base-source.json')
    inputs.update(R1 / 'base' / entry['path'] for entry in source['files'])
    print('Verifying and recording pristine base files...', flush=True)
    hashes = {str(path.relative_to(ROOT)): sha(path) for path in sorted(inputs)}
    OUT.mkdir()
    protocol = dict(created_at=now(), purpose='visible development baseline only',
        model=source['repo'], revision=source['revision'], adapter=None,
        system=SYSTEM, quantization='NF4 double quantization', compute_dtype='bf16',
        decoding=dict(do_sample=False, max_new_tokens=160, use_cache=True),
        seed=20261127, inputs=hashes, ids=[r['id'] for r in rows],
        human_review_status=manifest['status'], training_steps=0,
        independent_test_used=False, reference_answers_in_model_input=False)
    save(OUT / 'protocol.json', protocol)
    spec = importlib.util.spec_from_file_location('r38_base_loader', R1 / 'run.py')
    loader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loader)
    loader.setup()
    import torch
    import transformers
    torch.manual_seed(protocol['seed'])
    model, tokenizer = loader.load_full()
    if getattr(model, 'peft_config', None):
        raise RuntimeError('Adapter unexpectedly loaded')
    model.eval()
    model.requires_grad_(False)
    eos = model.generation_config.eos_token_id
    eos_ids = {eos} if isinstance(eos, int) else set(eos)
    report = ['# R38 原始底座开发题输出', '', '只读开发测试；不是盲测。参考答案未送入模型。', '']
    with (OUT / 'generations.jsonl').open('x', encoding='utf-8') as stream, torch.inference_mode():
        for row in rows:
            messages = [dict(role='system', content=SYSTEM), *row['messages'][:-1]]
            prompt = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_tensors='pt').to('cuda')
            start = time.perf_counter()
            output = model.generate(input_ids=prompt, attention_mask=torch.ones_like(prompt),
                do_sample=False, temperature=None, top_p=None, top_k=None, max_new_tokens=160,
                use_cache=True, pad_token_id=tokenizer.eos_token_id)
            tokens = output[0, prompt.shape[1]:].tolist()
            result = dict(id=row['id'], capability=row['capability'],
                messages=row['messages'][:-1], expected_behavior=row['expected_behavior'],
                reference=row['messages'][-1]['content'],
                answer=tokenizer.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False).strip(),
                prompt_tokens=prompt.shape[1], output_token_ids=tokens,
                stop='eos' if tokens and tokens[-1] in eos_ids else 'length',
                seconds=round(time.perf_counter()-start, 3))
            stream.write(json.dumps(result, ensure_ascii=False) + '\n')
            stream.flush()
            report.extend([f"## {row['id']} · {row['capability']}", ''])
            report.extend(f"{m['role']}：{m['content']}" for m in row['messages'][:-1])
            report.extend(['', '底座输出：' + result['answer'], '', '预期行为：' + row['expected_behavior'], '', '候选参考：' + result['reference'], ''])
            print(row['id'], result['stop'], len(tokens), flush=True)
    with (OUT / 'GENERATIONS.md').open('x', encoding='utf-8') as stream:
        stream.write('\n'.join(report))
    print('Verifying unchanged baseline and inputs before sealing...', flush=True)
    for relative, expected in hashes.items():
        if sha(ROOT / relative) != expected:
            raise RuntimeError('Input changed during generation: ' + relative)
    save(OUT / 'seal.json', dict(completed_at=now(), count=24,
        files={name: sha(OUT / name) for name in ('protocol.json', 'generations.jsonl', 'GENERATIONS.md')},
        torch_version=torch.__version__, transformers_version=transformers.__version__,
        gpu=torch.cuda.get_device_name(), base_files_unchanged=True, adapter=None,
        training_steps=0, independent_test_used=False))
    print('SEALED: 24/24; no training; pristine base unchanged', flush=True)

if __name__ == '__main__':
    main()
