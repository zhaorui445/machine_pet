# -*- coding: utf-8 -*-
"""Train the approved R75 tone block as QLoRA, with an 8-row validation split.

Anti-overfitting: one epoch, lr 5e-5, 36 replay rows, 8 stratified rows held out
of training and used only for validation loss and generation checks.
"""
import gc
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

ROOT = Path(r"E:\机器")
DEPS = ROOT / "data/petlm/experiments/xiaoman-qwen-last-answer-r1/deps"
sys.path[:0] = [str(DEPS), str(ROOT), str(ROOT / "virtual_pet")]
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

CACHE = ROOT / "data/petlm/runtime/inference-cache/qwen3-4b-nf4-v1"
R74 = ROOT / "data/petlm/dialogue/xiaoman-r74-tone-candidates"
R75 = ROOT / "data/petlm/dialogue/xiaoman-r75-tone-candidates"
REPLAY = ROOT / "data/petlm/dialogue/xiaoman-natural-chat-r37/train.approved.jsonl"
OUT = ROOT / "data/petlm/experiments/xiaoman-r75-tone-block"
SYSTEM = ("你叫小满，是陪在用户身边的小伙伴，不是客服。表达自然温和。"
          "像熟人聊天：先接住他刚说的一件具体事，再说一句你自己的感受或联想；一到两句就够，最多三句，说完就停。"
          "用户没要建议时，不给建议、不列清单、不讲道理，也不说“你应该”“建议你”“调整心态”。"
          "每轮最多问一个具体问题，问完就停；大多数时候不用提问，接住就好。"
          "不要用括号写旁白、内心独白或补充说明，直接说话。"
          "不要猜用户遇到了谁、家里怎么摆、做过什么；用户没有说的细节一律不补。"
          "你没有人身经历：不要编造自己的住处、过去、行程或做过的事，也不要把自己的事说成和用户一起经历。"
          "只把对话中明确提供的信息当作事实；不虚构现场的地点、设施或时间。")
MAX_LEN = 512
EPOCHS = 1
ACCUM = 4
LR = 5e-5
SEED = 20261129
EVAL_PROMPTS = ["今天被客户骂了一顿", "我最近总提不起劲", "我爸住院了", "今天相亲对象还不错",
                "室友半夜打游戏", "刚下夜班", "我把钥匙丢了", "今天被表扬了"]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(directory):
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("status") != "approved":
        raise RuntimeError(f"{directory.name} is not approved")
    for name, digest in manifest["sha256"].items():
        if sha(directory / name) != digest:
            raise RuntimeError(f"changed after approval: {name}")
    return [json.loads(line) for line in (directory / "candidates.pending.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]


def split(rows):
    groups = {}
    for row in rows:
        groups.setdefault(row["group"], []).append(row)
    holdout = [group[0] for _, group in sorted(groups.items())]
    for _, group in sorted(groups.items(), key=lambda item: -len(item[1])):
        if len(holdout) >= 8:
            break
        if len(group) > 1:
            holdout.append(group[1])
    ids = {row["id"] for row in holdout}
    return [row for row in rows if row["id"] not in ids], holdout


def encode(tokenizer, messages):
    full = tokenizer.apply_chat_template([{"role": "system", "content": SYSTEM}, *messages],
                                         tokenize=True, add_generation_prompt=False)
    prefix = tokenizer.apply_chat_template([{"role": "system", "content": SYSTEM}, *messages[:-1]],
                                           tokenize=True, add_generation_prompt=True)
    if full[:len(prefix)] != prefix:
        raise RuntimeError("chat template prefix mismatch")
    labels = [-100] * len(prefix) + full[len(prefix):]
    if len(full) > MAX_LEN:
        full, labels = full[-MAX_LEN:], labels[-MAX_LEN:]
    return {"input_ids": full, "labels": labels}


def to_tensors(tokenizer, row):
    item = encode(tokenizer, row["messages"])
    return (torch.tensor([item["input_ids"]], dtype=torch.long, device="cuda"),
            torch.tensor([item["labels"]], dtype=torch.long, device="cuda"))


def row_loss(model, tokenizer, row):
    ids, labels = to_tensors(tokenizer, row)
    output = model(input_ids=ids, attention_mask=torch.ones_like(ids), labels=labels, use_cache=False)
    return output.loss.item()


def validation_loss(model, tokenizer, rows):
    model.eval()
    losses = []
    with torch.inference_mode():
        for row in rows:
            losses.append(row_loss(model, tokenizer, row))
    return round(sum(losses) / len(losses), 4)


def generate(model, tokenizer, prompts, limit=64):
    model.eval()
    outputs, tokens = [], 0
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
            outputs.append({"prompt": prompt,
                            "reply": tokenizer.decode(new, skip_special_tokens=True).strip(),
                            "finish": "stop" if new and new[-1] == tokenizer.eos_token_id else "length"})
    seconds = time.perf_counter() - started
    return outputs, {"seconds": round(seconds, 2), "tokens": tokens,
                     "tokens_per_second": round(tokens / seconds, 1)}


def main():
    approved74, approved75 = load(R74), load(R75)
    train75, holdout = split(approved75)
    replay = [json.loads(line) for line in REPLAY.read_text(encoding="utf-8").splitlines() if line.strip()]
    OUT.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(CACHE, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(CACHE, local_files_only=True, dtype=torch.bfloat16,
                                                 device_map={"": 0}, attn_implementation="sdpa",
                                                 low_cpu_mem_usage=True)
    base_val = validation_loss(model, tokenizer, holdout)
    eval_prompts = [row["messages"][0]["content"] for row in holdout] + EVAL_PROMPTS
    before, before_speed = generate(model, tokenizer, eval_prompts)
    print(f"baseline val {base_val}", flush=True)

    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", r=8, lora_alpha=16,
                                             lora_dropout=0.05, target_modules=["q_proj", "v_proj"],
                                             bias="none"))
    model.config.use_cache = False
    model.train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=LR, weight_decay=0.0)
    samples = [(row, "r75") for row in approved74] + [(row, "r75") for row in train75] + [(row, "replay") for row in replay]
    order = list(range(len(samples)))
    random.Random(SEED).shuffle(order)
    torch.manual_seed(SEED)
    steps, tokens_seen, started = 0, 0, time.perf_counter()
    optimizer.zero_grad(set_to_none=True)
    log = {"rows_r74": len(approved74), "rows_r75_train": len(train75), "replay": len(replay),
           "holdout": [row["id"] for row in holdout], "epochs": EPOCHS, "lr": LR,
           "steps": [], "base_val": base_val}
    for position, index in enumerate(order):
        row, source = samples[index]
        ids, labels = to_tensors(tokenizer, row)
        output = model(input_ids=ids, attention_mask=torch.ones_like(ids), labels=labels, use_cache=False)
        loss = output.loss
        (loss / ACCUM).backward()
        tokens_seen += int((labels != -100).sum())
        if (position + 1) % ACCUM == 0 or position + 1 == len(order):
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            steps += 1
            log["steps"].append({"step": steps, "loss": round(loss.item(), 4), "source": source})
            if steps % 5 == 0:
                print(f"step {steps} loss {loss.item():.3f}", flush=True)
    seconds = time.perf_counter() - started
    model.save_pretrained(OUT / "adapter", safe_serialization=True)
    after_val = validation_loss(model, tokenizer, holdout)
    after, after_speed = generate(model, tokenizer, eval_prompts)
    log.update({"optimizer_steps": steps, "train_seconds": round(seconds, 1),
                "trained_tokens": tokens_seen, "val_after": after_val,
                "baseline": before, "after": after,
                "baseline_speed": before_speed, "after_speed": after_speed,
                "base_sha256": sha(CACHE / "cache-manifest.json"),
                "data_sha256": {"r74": sha(R74 / "candidates.pending.jsonl"),
                                "r75": sha(R75 / "candidates.pending.jsonl")}})
    (OUT / "training-report.json").write_text(json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"steps": steps, "seconds": round(seconds, 1),
                      "val_before": base_val, "val_after": after_val,
                      "before": before_speed, "after": after_speed}, ensure_ascii=False))
    del model, optimizer
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
