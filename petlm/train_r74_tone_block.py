# -*- coding: utf-8 -*-
"""Train the approved R74 tone block as QLoRA on the deployed Qwen3-4B NF4 model.

Same base, same quantization, LoRA r=8 on q_proj/v_proj only: inference cost is
unchanged. The adapter is saved for evaluation; deployment needs a separate
decision because the serving loader currently rejects adapters.
"""
import gc
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(r"E:\机器")
DEPS = ROOT / "data/petlm/experiments/xiaoman-qwen-last-answer-r1/deps"
sys.path[:0] = [str(DEPS), str(ROOT), str(ROOT / "virtual_pet")]
import os
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

CACHE = ROOT / "data/petlm/runtime/inference-cache/qwen3-4b-nf4-v1"
DATA = ROOT / "data/petlm/dialogue/xiaoman-r74-tone-candidates"
REPLAY = ROOT / "data/petlm/dialogue/xiaoman-natural-chat-r37/train.approved.jsonl"
OUT = ROOT / "data/petlm/experiments/xiaoman-r74-tone-block"
SYSTEM = ("你叫小满，是陪在用户身边的小伙伴，不是客服。表达自然温和。"
          "像熟人聊天：先接住他刚说的一件具体事，再说一句你自己的感受或联想；一到两句就够，最多三句，说完就停。"
          "用户没要建议时，不给建议、不列清单、不讲道理，也不说“你应该”“建议你”“调整心态”。"
          "每轮最多问一个具体问题，问完就停；大多数时候不用提问，接住就好。"
          "不要用括号写旁白、内心独白或补充说明，直接说话。"
          "不要猜用户遇到了谁、家里怎么摆、做过什么；用户没有说的细节一律不补。"
          "你没有人身经历：不要编造自己的住处、过去、行程或做过的事，也不要把自己的事说成和用户一起经历。"
          "只把对话中明确提供的信息当作事实；不虚构现场的地点、设施或时间。")
MAX_LEN = 512
EPOCHS = 3
ACCUM = 4
LR = 1e-4
SEED = 20261129
EVAL_PROMPTS = ["今天上班好累啊", "被领导当众批评了，有点难受", "我升职了！！！",
                "你猜我今天遇到谁了", "我养的多肉好像快死了", "周末不知道干嘛",
                "我就是想说说，不需要建议", "好无聊啊"]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_rows():
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("status") != "approved":
        raise RuntimeError("R74 data is not approved")
    for name, digest in manifest["sha256"].items():
        if sha(DATA / name) != digest:
            raise RuntimeError(f"approved file changed: {name}")
    rows = [json.loads(line) for line in (DATA / "candidates.pending.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    if any(row["status"] != "human_review_pass" for row in rows):
        raise RuntimeError("unreviewed candidate rows present")
    replay = [json.loads(line) for line in REPLAY.read_text(encoding="utf-8").splitlines() if line.strip()]
    return rows, replay


def encode(tokenizer, messages):
    full = tokenizer.apply_chat_template(
        [{"role": "system", "content": SYSTEM}, *messages], tokenize=True, add_generation_prompt=False)
    prefix = tokenizer.apply_chat_template(
        [{"role": "system", "content": SYSTEM}, *messages[:-1]], tokenize=True, add_generation_prompt=True)
    if full[:len(prefix)] != prefix:
        raise RuntimeError("chat template prefix mismatch")
    labels = [-100] * len(prefix) + full[len(prefix):]
    if len(full) > MAX_LEN:
        full, labels = full[-MAX_LEN:], labels[-MAX_LEN:]
    if all(label == -100 for label in labels):
        raise RuntimeError("row has no trained answer")
    return {"input_ids": full, "labels": labels}


def batch(tokenizer, rows):
    items = [encode(tokenizer, row["messages"]) for row in rows]
    width = max(len(item["input_ids"]) for item in items)
    pad = tokenizer.pad_token_id or tokenizer.eos_token_id
    ids = [item["input_ids"] + [pad] * (width - len(item["input_ids"])) for item in items]
    labels = [item["labels"] + [-100] * (width - len(item["labels"])) for item in items]
    return (torch.tensor(ids, dtype=torch.long, device="cuda"),
            torch.tensor(labels, dtype=torch.long, device="cuda"))


def generate(model, tokenizer, prompts, limit=64):
    model.eval()
    outputs = []
    tokens = 0
    started = time.perf_counter()
    with torch.inference_mode():
        for prompt in prompts:
            ids = tokenizer.apply_chat_template(
                [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
                tokenize=True, add_generation_prompt=True, return_tensors="pt").to("cuda")
            out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=False,
                                 max_new_tokens=limit, use_cache=True, pad_token_id=tokenizer.eos_token_id)
            new = out[0, ids.shape[1]:].tolist()
            tokens += len(new)
            outputs.append({"prompt": prompt, "reply": tokenizer.decode(new, skip_special_tokens=True).strip(),
                            "finish": "stop" if new and new[-1] == tokenizer.eos_token_id else "length"})
    seconds = time.perf_counter() - started
    return outputs, {"seconds": round(seconds, 2), "tokens": tokens, "tokens_per_second": round(tokens / seconds, 1)}


def main():
    rows, replay = load_rows()
    OUT.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(CACHE, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(CACHE, local_files_only=True, dtype=torch.bfloat16,
                                                 device_map={"": 0}, attn_implementation="sdpa",
                                                 low_cpu_mem_usage=True)
    model.eval()
    before, before_speed = generate(model, tokenizer, EVAL_PROMPTS)
    print("baseline generations ready", flush=True)

    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", r=8, lora_alpha=16,
                                             lora_dropout=0.05, target_modules=["q_proj", "v_proj"],
                                             bias="none"))
    model.config.use_cache = False
    model.train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=LR, weight_decay=0.0)
    torch.manual_seed(SEED)
    samples = [(row, "r74") for row in rows] + [(row, "replay") for row in replay]
    log = {"rows": len(rows), "replay": len(replay), "epochs": EPOCHS, "accum": ACCUM,
           "lr": LR, "max_len": MAX_LEN, "steps": [], "started_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    step, tokens_seen = 0, 0
    started = time.perf_counter()
    optimizer.zero_grad(set_to_none=True)
    for epoch in range(EPOCHS):
        order = list(range(len(samples)))
        import random
        random.Random(SEED + epoch).shuffle(order)
        for position in order:
            row, source = samples[position]
            ids, labels = batch(tokenizer, [row])
            output = model(input_ids=ids, attention_mask=torch.ones_like(ids), labels=labels, use_cache=False)
            loss = output.loss
            (loss / ACCUM).backward()
            tokens_seen += int((labels != -100).sum())
            if (position + 1) % ACCUM == 0:
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                log["steps"].append({"step": step, "loss": round(loss.item(), 4), "epoch": epoch + 1})
                if step % 5 == 0:
                    print(f"step {step} loss {loss.item():.3f}", flush=True)
    optimizer.step()
    seconds = time.perf_counter() - started
    model.save_pretrained(OUT / "adapter", safe_serialization=True)
    model.eval()
    after, after_speed = generate(model, tokenizer, EVAL_PROMPTS)
    log.update({"optimizer_steps": step, "trained_tokens": tokens_seen,
                "train_seconds": round(seconds, 1),
                "baseline": before, "after": after,
                "baseline_speed": before_speed, "after_speed": after_speed,
                "base_sha256": sha(CACHE / "cache-manifest.json"),
                "data_sha256": sha(DATA / "candidates.pending.jsonl")})
    (OUT / "training-report.json").write_text(json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"steps": step, "seconds": round(seconds, 1),
                      "before": before_speed, "after": after_speed}, ensure_ascii=False))
    del model, optimizer
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
