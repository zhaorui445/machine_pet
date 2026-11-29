"""Frozen-data, block-gated LoRA trial for approved R37 natural dialogue."""
from __future__ import annotations

from collections import defaultdict
import argparse
import gc
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import sys
import time


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[3]
R1 = HERE.with_name("xiaoman-qwen-last-answer-r1")
R37 = PROJECT / "data/petlm/dialogue/xiaoman-natural-chat-r37"
OLD_NATURAL = PROJECT / "data/petlm/dialogue/xiaoman-synthetic-sft-r1"
OLD_RECEIPTS = PROJECT / "data/petlm/dialogue/xiaoman-receipts-sft-r3"
SYSTEM = ("你是小满，一个中文文字助手。直接回应用户最后一句，并保留仍然有效的条件。"
          "普通生活分享要自然承接，不改写成状态日志，不虚构用户没说的天气、感受、地点或计划。"
          "用户没有请求建议时不要额外安排任务。缺少关键条件时只问一个必要问题。"
          "没有真实工具结果时，不声称已经执行提醒、记忆、发送或外部操作。")
SEED = 20261126
STEPS_PER_BLOCK = 8
MAXIMUM_BLOCKS = 4
ACCUMULATION = 6
LR = 2e-5
MAX_CONTEXT = 512
MAX_NEW_TOKENS = 160
TARGETS = ["q_proj", "v_proj"]
TRAINING_APPROVAL_FILES = {
    "candidates.pending.jsonl",
    "review-decisions.approved.jsonl",
    "approval.json",
    "train.approved.jsonl",
    "development.approved.jsonl",
    "training-plan.draft.json",
}


def load_prior():
    spec = importlib.util.spec_from_file_location("xiaoman_r1_runner", R1 / "run.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.setup()
    return module


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def lines(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def write(path: Path, value) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_lines(path: Path, rows) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(path)


def verify_approval():
    approved = read(R37 / "approved-manifest.json")
    if approved["status"] != "approved_snapshot_frozen_training_not_started" or approved["training_started"]:
        raise RuntimeError("R37 approved snapshot is not frozen and untrained")
    if (approved["candidate_count"], approved["train_count"], approved["development_count"],
            approved["internal_test_count"]) != (48, 36, 12, 16):
        raise RuntimeError("R37 approved split counts changed")
    if not TRAINING_APPROVAL_FILES.issubset(approved["files"]):
        raise RuntimeError("R37 training approval file list is incomplete")
    # Internal-test prompts and answers stay unopened until the candidate is fixed.
    for name in sorted(TRAINING_APPROVAL_FILES):
        expected = approved["files"][name]
        if sha(R37 / name) != expected:
            raise RuntimeError(f"R37 approved file changed: {name}")
    approval = read(R37 / "approval.json")
    if approval["status"] != "all_48_approved" or approval["count"] != 48:
        raise RuntimeError("R37 item-level approval is incomplete")
    if sha(R37 / "approval.json") != approved["approval_sha256"]:
        raise RuntimeError("R37 approval hash does not match the approved manifest")
    return approved


def verify_old_approvals():
    natural_approval = read(R1 / "approval.json")
    natural_rows = lines(OLD_NATURAL / "candidates.jsonl")
    approved_pairs = {(row["id"], row["content_sha256"]) for row in natural_approval["approved"]}
    if len(natural_rows) != 144 or approved_pairs != {(row["id"], row["content_sha256"]) for row in natural_rows}:
        raise RuntimeError("Old natural replay approval does not cover exactly 144 rows")
    receipt_approval = read(OLD_RECEIPTS / "review-approval.json")
    receipt_rows = lines(OLD_RECEIPTS / "candidates.jsonl")
    receipt_pairs = {(row["id"], row["content_sha256"]) for row in receipt_approval["decisions"]
                     if row["decision"] == "approved"}
    if len(receipt_rows) != 36 or receipt_pairs != {(row["id"], row["content_sha256"]) for row in receipt_rows}:
        raise RuntimeError("Old receipt replay approval does not cover exactly 36 rows")
    return natural_rows, receipt_rows


def tokenize_row(tokenizer, row, group):
    messages = row["messages"]
    roles = [message["role"] for message in messages]
    if not messages or roles[-1] != "assistant" or roles != ["user", "assistant"] * (len(messages) // 2):
        raise ValueError(f"Invalid alternating dialogue: {row['id']}")
    prefix_messages = [dict(role="system", content=SYSTEM), *messages[:-1]]
    full_messages = [dict(role="system", content=SYSTEM), *messages]
    prefix = tokenizer.apply_chat_template(prefix_messages, add_generation_prompt=True, tokenize=True)
    full = tokenizer.apply_chat_template(full_messages, add_generation_prompt=False, tokenize=True)
    if full[:len(prefix)] != prefix:
        raise ValueError(f"Prompt prefix mismatch: {row['id']}")
    end = full.index(tokenizer.eos_token_id, len(prefix))
    labels = [-100] * len(prefix) + full[len(prefix):end + 1]
    if len(labels) > MAX_CONTEXT:
        raise ValueError(f"Dialogue exceeds context limit: {row['id']}")
    return dict(id=row["id"], group=group, input_ids=full[:end + 1], labels=labels,
                supervised_tokens=end + 1 - len(prefix), messages=messages,
                content_sha256=row["content_sha256"])


def prepare():
    if (HERE / "protocol.json").exists():
        raise FileExistsError("R37 block protocol already exists and must not be overwritten")
    verify_approval()
    natural_rows, receipt_rows = verify_old_approvals()
    r = load_prior()
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(R1 / "base", local_files_only=True)

    new_train = lines(R37 / "train.approved.jsonl")
    new_dev = lines(R37 / "development.approved.jsonl")
    if len(new_train) != 36 or len(new_dev) != 12:
        raise RuntimeError("R37 frozen split counts changed")

    natural_by_topic = defaultdict(list)
    for row in natural_rows:
        natural_by_topic[row["topic"]].append(row)
    natural_replay, natural_dev = [], []
    for topic in sorted(natural_by_topic):
        values = natural_by_topic[topic]
        if len(values) < 3:
            raise RuntimeError(f"Not enough old natural rows for topic {topic}")
        natural_replay.extend(values[:-2])
        natural_dev.extend(values[-2:])

    receipt_by_group = defaultdict(list)
    for row in receipt_rows:
        receipt_by_group[row["group"]].append(row)
    receipt_groups = sorted(receipt_by_group)
    receipt_dev_groups = set(receipt_groups[-3:])
    receipt_replay = [row for group in receipt_groups if group not in receipt_dev_groups
                      for row in receipt_by_group[group]]
    receipt_dev = [row for group in receipt_groups if group in receipt_dev_groups
                   for row in receipt_by_group[group]]
    if len(natural_dev) != 30 or len(receipt_dev) != 9:
        raise RuntimeError("Protected old validation split changed")

    training = ([tokenize_row(tokenizer, row, "new_natural_train") for row in new_train]
                + [tokenize_row(tokenizer, row, "old_natural_replay") for row in natural_replay]
                + [tokenize_row(tokenizer, row, "old_receipt_replay") for row in receipt_replay])
    validation = ([tokenize_row(tokenizer, row, "new_natural_development") for row in new_dev]
                  + [tokenize_row(tokenizer, row, "old_natural_development") for row in natural_dev]
                  + [tokenize_row(tokenizer, row, "old_receipt_development") for row in receipt_dev])
    write_lines(HERE / "training-prepared.jsonl", training)
    write_lines(HERE / "validation-prepared.jsonl", validation)

    rng = random.Random(SEED)
    pools = {
        "new": [row["id"] for row in training if row["group"] == "new_natural_train"],
        "natural": [row["id"] for row in training if row["group"] == "old_natural_replay"],
        "receipt": [row["id"] for row in training if row["group"] == "old_receipt_replay"],
    }
    for values in pools.values():
        rng.shuffle(values)
    positions = {name: 0 for name in pools}

    def take(name, count):
        result = []
        for _ in range(count):
            values = pools[name]
            if positions[name] and positions[name] % len(values) == 0:
                rng.shuffle(values)
            result.append(values[positions[name] % len(values)])
            positions[name] += 1
        return result

    schedule = []
    for step in range(1, STEPS_PER_BLOCK * MAXIMUM_BLOCKS + 1):
        ids = take("new", 3) + take("natural", 2) + take("receipt", 1)
        rng.shuffle(ids)
        schedule.append(dict(step=step, block=(step - 1) // STEPS_PER_BLOCK + 1, ids=ids))
    write(HERE / "schedule.json", schedule)

    base_source = read(R1 / "base-source.json")
    protocol = dict(
        kind="xiaoman_qwen_natural_r37_block_protocol_v1", status="frozen_ready_for_baseline",
        model=base_source["repo"], revision=base_source["revision"], system=SYSTEM,
        seed=SEED, steps_per_block=STEPS_PER_BLOCK, maximum_blocks=MAXIMUM_BLOCKS,
        maximum_steps=STEPS_PER_BLOCK * MAXIMUM_BLOCKS, accumulation=ACCUMULATION,
        learning_rate=LR, max_context=MAX_CONTEXT, max_new_tokens=MAX_NEW_TOKENS,
        lora=dict(rank=8, alpha=16, dropout=0.05, targets=TARGETS,
                  quantization="NF4 double quantization", dtype="bf16"),
        sampling_per_step=dict(new_natural=3, old_natural_replay=2, old_receipt_replay=1),
        validation_counts=dict(new_natural=12, old_natural=30, old_receipt=9),
        guards=dict(maximum_old_group_relative_loss_regression=0.02,
                    require_new_natural_loss_improvement=True,
                    require_developer_generation_review_before_next_block=True),
        files={
            "r37_approved_manifest": sha(R37 / "approved-manifest.json"),
            "r37_train": sha(R37 / "train.approved.jsonl"),
            "r37_development": sha(R37 / "development.approved.jsonl"),
            "old_natural_approval": sha(R1 / "approval.json"),
            "old_natural_candidates": sha(OLD_NATURAL / "candidates.jsonl"),
            "old_receipt_approval": sha(OLD_RECEIPTS / "review-approval.json"),
            "old_receipt_candidates": sha(OLD_RECEIPTS / "candidates.jsonl"),
            "base_source": sha(R1 / "base-source.json"),
            "training_prepared": sha(HERE / "training-prepared.jsonl"),
            "validation_prepared": sha(HERE / "validation-prepared.jsonl"),
            "schedule": sha(HERE / "schedule.json"),
            "runner": sha(Path(__file__)),
        },
        internal_test_read_or_used=False, training_started=False)
    write(HERE / "protocol.json", protocol)
    print(json.dumps({key: value for key, value in protocol.items() if key != "files"}, ensure_ascii=False, indent=2))


def verify_protocol():
    protocol = read(HERE / "protocol.json")
    if protocol["kind"] != "xiaoman_qwen_natural_r37_block_protocol_v1":
        raise RuntimeError("Unexpected protocol kind")
    mapping = {
        "r37_approved_manifest": R37 / "approved-manifest.json",
        "r37_train": R37 / "train.approved.jsonl",
        "r37_development": R37 / "development.approved.jsonl",
        "old_natural_approval": R1 / "approval.json",
        "old_natural_candidates": OLD_NATURAL / "candidates.jsonl",
        "old_receipt_approval": OLD_RECEIPTS / "review-approval.json",
        "old_receipt_candidates": OLD_RECEIPTS / "candidates.jsonl",
        "base_source": R1 / "base-source.json",
        "training_prepared": HERE / "training-prepared.jsonl",
        "validation_prepared": HERE / "validation-prepared.jsonl",
        "schedule": HERE / "schedule.json",
        "runner": Path(__file__),
    }
    for name, path in mapping.items():
        if sha(path) != protocol["files"][name]:
            raise RuntimeError(f"Frozen protocol input changed: {name}")
    return protocol


def row_loss(model, row, torch):
    from torch.nn.functional import cross_entropy
    ids = torch.tensor([row["input_ids"]], dtype=torch.long, device="cuda")
    labels = torch.tensor(row["labels"], dtype=torch.long, device="cuda")
    positions = (labels[1:] != -100).nonzero().flatten()
    output = model(input_ids=ids, logits_to_keep=positions, use_cache=False).logits[0]
    loss_sum = cross_entropy(output.float(), labels[positions + 1], reduction="sum")
    tokens = len(positions)
    value = loss_sum.item()
    del ids, labels, positions, output, loss_sum
    return value, tokens


def evaluate_losses(model, validation, torch):
    model.eval()
    totals = defaultdict(float)
    counts = defaultdict(int)
    with torch.inference_mode():
        for row in validation:
            value, tokens = row_loss(model, row, torch)
            totals[row["group"]] += value
            counts[row["group"]] += tokens
    return {group: totals[group] / counts[group] for group in sorted(totals)}


def generate_development(model, tokenizer, destination, torch):
    if destination.exists():
        raise FileExistsError(destination)
    rows = lines(R37 / "development.approved.jsonl")
    output_rows = []
    eos = model.generation_config.eos_token_id
    eos_ids = {eos} if isinstance(eos, int) else set(eos)
    model.eval()
    with torch.inference_mode():
        for row in rows:
            prompt_messages = [dict(role="system", content=SYSTEM), *row["messages"][:-1]]
            prompt = tokenizer.apply_chat_template(prompt_messages, tokenize=True,
                      add_generation_prompt=True, return_tensors="pt").to("cuda")
            started = time.perf_counter()
            generated = model.generate(input_ids=prompt, attention_mask=torch.ones_like(prompt),
                do_sample=False, temperature=None, top_p=None, top_k=None, use_cache=True,
                max_new_tokens=MAX_NEW_TOKENS, pad_token_id=tokenizer.eos_token_id)
            tokens = generated[0, prompt.shape[1]:].tolist()
            answer = tokenizer.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False).strip()
            output_rows.append(dict(id=row["id"], topic=row["topic"], answer=answer,
                               reference=row["messages"][-1]["content"], new_tokens=len(tokens),
                               stop="eos" if tokens and tokens[-1] in eos_ids else "length",
                               seconds=round(time.perf_counter() - started, 3)))
            print(destination.stem, row["id"], len(tokens), output_rows[-1]["stop"], flush=True)
    write_lines(destination, output_rows)


def load_model():
    r = load_prior()
    return (*r.load_full(), r)


def baseline():
    protocol = verify_protocol()
    if (HERE / "baseline-metrics.json").exists() or (HERE / "baseline-generations.jsonl").exists():
        raise FileExistsError("Baseline is already sealed")
    import torch
    model, tokenizer, _r = load_model()
    validation = lines(HERE / "validation-prepared.jsonl")
    metrics = evaluate_losses(model, validation, torch)
    generate_development(model, tokenizer, HERE / "baseline-generations.jsonl", torch)
    result = dict(kind="r37_block_baseline_v1", protocol_sha256=sha(HERE / "protocol.json"),
                  validation_loss=metrics, generation_sha256=sha(HERE / "baseline-generations.jsonl"),
                  internal_test_read_or_used=False)
    write(HERE / "baseline-metrics.json", result)
    protocol["status"] = "baseline_sealed_training_not_started"
    protocol["baseline_metrics_sha256"] = sha(HERE / "baseline-metrics.json")
    protocol["baseline_generations_sha256"] = sha(HERE / "baseline-generations.jsonl")
    write(HERE / "protocol.json", protocol)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    del model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()


def train_block(block):
    protocol = verify_protocol()
    if not 1 <= block <= MAXIMUM_BLOCKS:
        raise ValueError("Block must be between 1 and 4")
    if not (HERE / "baseline-metrics.json").exists():
        raise RuntimeError("Baseline must be sealed before training")
    if protocol["status"] != "baseline_sealed_training_not_started":
        raise RuntimeError("Frozen baseline protocol is not ready for block training")
    if sha(HERE / "baseline-metrics.json") != protocol.get("baseline_metrics_sha256"):
        raise RuntimeError("Sealed baseline metrics changed")
    if sha(HERE / "baseline-generations.jsonl") != protocol.get("baseline_generations_sha256"):
        raise RuntimeError("Sealed baseline generations changed")
    destination = HERE / f"block-{block:02d}"
    if destination.exists():
        raise FileExistsError(f"{destination} already exists")
    if block > 1:
        prior = HERE / f"block-{block - 1:02d}"
        review_path = prior / "developer-review.json"
        if not review_path.exists() or not read(review_path).get("approved_to_continue"):
            raise RuntimeError("Prior block lacks an explicit passing developer review")
    import torch
    model, tokenizer, _r = load_model()
    # load_model initializes the frozen local dependency directory used by PEFT.
    from peft import LoraConfig, PeftModel, get_peft_model
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    if block == 1:
        torch.manual_seed(SEED)
        model = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", r=8, lora_alpha=16,
            lora_dropout=0.05, target_modules=TARGETS, bias="none"))
    else:
        model = PeftModel.from_pretrained(model, HERE / f"block-{block - 1:02d}/adapter", is_trainable=True)
    params = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not params or not all("lora_" in name for name, parameter in model.named_parameters() if parameter.requires_grad):
        raise RuntimeError("Unexpected trainable parameter set")
    optimizer = torch.optim.AdamW(params, lr=LR)
    if block > 1:
        optimizer.load_state_dict(torch.load(HERE / f"block-{block - 1:02d}/optimizer.pt",
                                             map_location="cuda", weights_only=True))
    training = {row["id"]: row for row in lines(HERE / "training-prepared.jsonl")}
    schedule = read(HERE / "schedule.json")
    selected = [entry for entry in schedule if entry["block"] == block]
    if len(selected) != STEPS_PER_BLOCK:
        raise RuntimeError("Frozen block schedule has the wrong length")
    destination.mkdir()
    model.train()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    progress = []
    with (destination / "training-progress.jsonl").open("x", encoding="utf-8") as log:
        for entry in selected:
            batch = [training[row_id] for row_id in entry["ids"]]
            total_tokens = sum(row["supervised_tokens"] for row in batch)
            optimizer.zero_grad(set_to_none=True)
            loss_value = 0.0
            for row in batch:
                ids = torch.tensor([row["input_ids"]], dtype=torch.long, device="cuda")
                labels = torch.tensor(row["labels"], dtype=torch.long, device="cuda")
                positions = (labels[1:] != -100).nonzero().flatten()
                if len(positions) != row["supervised_tokens"]:
                    raise RuntimeError(f"Supervised token count changed: {row['id']}")
                logits = model(input_ids=ids, logits_to_keep=positions, use_cache=False).logits[0]
                from torch.nn.functional import cross_entropy
                loss = cross_entropy(logits.float(), labels[positions + 1], reduction="sum") / total_tokens
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite loss on {row['id']}")
                loss.backward()
                loss_value += loss.item()
                del ids, labels, positions, logits, loss
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            optimizer.step()
            record = dict(step=entry["step"], block=block, ids=entry["ids"], target_tokens=total_tokens,
                          loss=round(loss_value, 6), grad_norm=round(norm.item(), 6),
                          seconds=round(time.perf_counter() - started, 2))
            progress.append(record)
            log.write(json.dumps(record, ensure_ascii=False) + "\n")
            log.flush()
            print(f"block={block} step={entry['step']} loss={record['loss']}", flush=True)
    model.save_pretrained(destination / "adapter", safe_serialization=True)
    torch.save(optimizer.state_dict(), destination / "optimizer.pt")
    validation = lines(HERE / "validation-prepared.jsonl")
    metrics = evaluate_losses(model, validation, torch)
    generate_development(model, tokenizer, destination / "generations.jsonl", torch)
    baseline_metrics = read(HERE / "baseline-metrics.json")["validation_loss"]
    old_guards = {
        group: metrics[group] <= baseline_metrics[group] * 1.02
        for group in ("old_natural_development", "old_receipt_development")
    }
    new_improved = metrics["new_natural_development"] < baseline_metrics["new_natural_development"]
    result = dict(kind="r37_lora_block_result_v1", block=block,
                  first_step=selected[0]["step"], last_step=selected[-1]["step"],
                  validation_loss=metrics, baseline_validation_loss=baseline_metrics,
                  new_natural_loss_improved=new_improved, old_group_guards=old_guards,
                  loss_gate_passed=new_improved and all(old_guards.values()),
                  generation_sha256=sha(destination / "generations.jsonl"),
                  adapter_sha256=sha(destination / "adapter/adapter_model.safetensors"),
                  optimizer_sha256=sha(destination / "optimizer.pt"),
                  peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
                  elapsed_seconds=round(time.perf_counter() - started, 2),
                  developer_generation_review_required=True,
                  internal_test_read_or_used=False)
    write(destination / "metrics.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    del model, tokenizer, optimizer
    gc.collect()
    torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("prepare")
    sub.add_parser("baseline")
    train_parser = sub.add_parser("train-block")
    train_parser.add_argument("--block", type=int, required=True)
    args = parser.parse_args()
    {"prepare": prepare, "baseline": baseline,
     "train-block": lambda: train_block(args.block)}[args.command]()


if __name__ == "__main__":
    main()
