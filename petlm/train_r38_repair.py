"""One 8-step R38 trial using the reviewed changes and approved replay only."""
from collections import Counter, defaultdict
from difflib import SequenceMatcher
import hashlib
import importlib.util
import json
import random
import re

from petlm.evaluate_natural_chat_r38 import ROOT, PACKET, OUT as BASELINE, SYSTEM, sha, read, save, now

PARENT = BASELINE.with_name("xiaoman-qwen-natural-r37-blocks")
OUT = BASELINE.with_name("xiaoman-r38-repair-trial")
REVIEW = PACKET / "REPAIR-REVIEW.md"
REVIEW_SHA = "604527430172078310849daf403e90188cb6236572f0643a427a4fac142d19fe"
R38_TRAIN = PACKET / "train-candidates.pending.jsonl"
R38_DEV = PACKET / "development.pending.jsonl"
SEED = 20261127
STEPS = 8
LR = 2e-5


def lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def module(path):
    spec = importlib.util.spec_from_file_location("r37_helpers", path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def digest(messages):
    return hashlib.sha256(json.dumps(messages, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def reviewed_rows():
    if sha(REVIEW) != REVIEW_SHA or sha(R38_TRAIN) != read(PACKET / "manifest.json")["files"][R38_TRAIN.name]:
        raise ValueError("Reviewed source changed")
    old = {row["id"]: row for row in lines(R38_TRAIN)}
    sections = re.split(r"(?m)^### (XM-R38-(?:REPAIR-)?\d{3}) ·[^\n]*\n", REVIEW.read_text(encoding="utf-8"))
    capabilities = ["最新条件直接执行", "代写直接完成", "自然承接去重复",
                    "简洁情绪回应", "单一必要澄清", "失败状态与下一步"]
    reviewed = []
    for row_id, section in zip(sections[1::2], sections[2::2]):
        if row_id in old:
            row = old[row_id]
            messages = [dict(m) for m in row["messages"]]
            for prefix, index in (("建议把首个用户回合改为", 0), ("建议首个助手回合", 1), ("建议末答", 3)):
                match = re.search(rf"(?m)^{prefix}「([^」]+)」", section)
                if match:
                    messages[index]["content"] = match[1]
            if messages == row["messages"]:
                raise ValueError("No reviewed edit extracted: " + row_id)
            capability = row["capability"]
        else:
            turns = re.findall(r"(?m)^> (用户|助手)　(.+)$", section)
            if [role for role, _ in turns] != ["用户", "助手"] * 2:
                raise ValueError("Invalid reviewed dialogue: " + row_id)
            messages = [dict(role={"用户": "user", "助手": "assistant"}[role], content=content) for role, content in turns]
            capability = capabilities[int(row_id.rsplit("-", 1)[1]) - 1]
        reviewed.append(dict(id=row_id, capability=capability, messages=messages, content_sha256=digest(messages)))
    if len(reviewed) != 16 or len({row["id"] for row in reviewed}) != 16:
        raise ValueError("User reviewed exactly 16 dialogues")
    return reviewed


def normalized(text):
    return re.sub(r"[\W_]+", "", text).casefold()


def signature(row):
    return tuple(normalized(m["content"]) for m in row["messages"] if m["role"] == "user")


def similarity(left, right):
    return SequenceMatcher(None, "\n".join(left), "\n".join(right), autojunk=False).ratio()


def draw_schedule(pools):
    rng = random.Random(SEED)
    new_groups = defaultdict(list)
    for row in pools["new"]:
        new_groups[row["capability"]].append(row)
    new_order = []
    for _ in range(2):
        shuffled = {name: rng.sample(rows, len(rows)) for name, rows in sorted(new_groups.items())}
        while shuffled:
            names = list(shuffled)
            rng.shuffle(names)
            for name in names:
                new_order.append(shuffled[name].pop())
                if not shuffled[name]:
                    del shuffled[name]
    # Keep a boundary between the first complete pass and the eight replays.
    if len({row["id"] for row in new_order[15:18]}) != len(new_order[15:18]):
        index = next(i for i in range(18, len(new_order))
                     if new_order[i]["id"] not in {new_order[15]["id"], new_order[17]["id"]})
        new_order[16], new_order[index] = new_order[index], new_order[16]
    natural = rng.sample(pools["old_natural"], 2 * STEPS)
    receipts = rng.sample(pools["old_receipt"], STEPS)
    schedule = []
    for step in range(STEPS):
        batch = new_order[step*3:step*3+3] + natural[step*2:step*2+2] + receipts[step:step+1]
        assert len({row["id"] for row in batch}) == 6
        rng.shuffle(batch)
        schedule.append([row["id"] for row in batch])
    return schedule


def setup_data(helper):
    parent = helper.verify_protocol()
    helper.verify_old_approvals()
    base_seal = read(BASELINE / "seal.json")
    for name, expected in base_seal["files"].items():
        assert sha(BASELINE / name) == expected
    assert sha(R38_DEV) == read(PACKET / "manifest.json")["files"][R38_DEV.name]
    assert helper.SYSTEM == SYSTEM
    new = reviewed_rows()
    old_dev = [r for r in lines(PARENT / "validation-prepared.jsonl") if r["group"].startswith("old_")]
    assert Counter(r["group"] for r in old_dev) == {"old_natural_development": 30, "old_receipt_development": 9}
    new_dev = lines(R38_DEV)
    assert len(new_dev) == 24
    dev = old_dev + new_dev
    holdout = [signature(row) for row in dev]
    history = [signature(row) for row in lines(PACKET.with_name("xiaoman-natural-chat-r37") / "candidates.pending.jsonl")]
    history.extend(signature(row) for row in lines(PARENT / "training-prepared.jsonl"))
    for i, row in enumerate(new):
        maximum = max(similarity(signature(row), other) for other in holdout + history + [signature(r) for r in new[:i]])
        if maximum >= 0.86:
            raise ValueError(f"Near duplicate in reviewed data: {row['id']} {maximum:.3f}")
        row["maximum_context_similarity"] = round(maximum, 4)
    pools = {"new": new, "old_natural": [], "old_receipt": []}
    excluded = []
    for row in lines(PARENT / "training-prepared.jsonl"):
        group = {"old_natural_replay": "old_natural", "old_receipt_replay": "old_receipt"}.get(row["group"])
        if group is None:
            continue
        maximum = max(similarity(signature(row), other) for other in holdout)
        if maximum >= 0.86:
            excluded.append(dict(id=row["id"], similarity=maximum))
        else:
            pools[group].append(row)
    assert not {r["id"] for pool in pools.values() for r in pool} & {r["id"] for r in dev}
    schedule = draw_schedule(pools)
    return new, dev, pools, schedule, excluded, parent


def generate(model, tokenizer, rows, target, torch):
    model.eval()
    eos = model.generation_config.eos_token_id
    eos_ids = {eos} if isinstance(eos, int) else set(eos)
    with target.open("x", encoding="utf-8") as stream, torch.inference_mode():
        for row in rows:
            prompt = tokenizer.apply_chat_template([dict(role="system", content=SYSTEM), *row["messages"][:-1]],
                add_generation_prompt=True, tokenize=True, return_tensors="pt").to("cuda")
            result = model.generate(input_ids=prompt, attention_mask=torch.ones_like(prompt), do_sample=False,
                temperature=None, top_p=None, top_k=None, use_cache=True,
                max_new_tokens=160, pad_token_id=tokenizer.eos_token_id)
            tokens = result[0, prompt.shape[1]:].tolist()
            answer = tokenizer.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False).strip()
            stream.write(json.dumps(dict(id=row["id"], answer=answer, stop="eos" if tokens and tokens[-1] in eos_ids else "length",
                        output_token_ids=tokens), ensure_ascii=False) + "\n")
            stream.flush()
        print(f"{target.name}: {len(rows)}", flush=True)


def train(model, prepared, schedule, torch):
    from peft import LoraConfig, get_peft_model
    from torch.nn.functional import cross_entropy

    torch.manual_seed(SEED)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", r=8, lora_alpha=16,
        lora_dropout=0.05, target_modules=["q_proj", "v_proj"], bias="none"))
    params = [p for p in model.parameters() if p.requires_grad]
    assert params and all("lora_" in name for name, p in model.named_parameters() if p.requires_grad)
    optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=0.01)
    model.train()
    with (OUT / "progress.jsonl").open("x", encoding="utf-8") as log:
        for index, ids in enumerate(schedule, 1):
            optimizer.zero_grad(set_to_none=True)
            batch = [prepared[row_id] for row_id in ids]
            n = sum(r["supervised_tokens"] for r in batch)
            running = 0.0
            for row in batch:
                tokens = torch.tensor([row["input_ids"]], device="cuda")
                labels = torch.tensor(row["labels"], device="cuda")
                positions = (labels[1:] != -100).nonzero().flatten()
                assert len(positions) == row["supervised_tokens"]
                logits = model(input_ids=tokens, logits_to_keep=positions, use_cache=False).logits[0]
                loss = cross_entropy(logits.float(), labels[positions + 1], reduction="sum") / n
                if not torch.isfinite(loss).item():
                    raise RuntimeError("Nonfinite loss")
                loss.backward()
                running += loss.item()
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True).item()
            optimizer.step()
            log.write(json.dumps(dict(step=index, ids=ids, supervised_tokens=n, loss=running, grad_norm=norm)) + "\n")
            log.flush()
            print(f"step {index}/{STEPS}: {running:.5f}", flush=True)
    model.save_pretrained(OUT / "adapter", safe_serialization=True)
    torch.save(optimizer.state_dict(), OUT / "optimizer.pt")
    return model


def main():
    if OUT.exists():
        raise FileExistsError("Trial already exists")
    helper = module(PARENT / "run.py")
    new, dev, pools, schedule, excluded, parent = setup_data(helper)
    assert len(schedule) == STEPS
    OUT.mkdir()
    helper.write_lines(OUT / "reviewed-training.jsonl", new)
    save(OUT / "approval.json", dict(recorded_at=now(), statement="R38修订审核稿通过，按顺序改进模型",
        source="user approval in project chat", review_sha256=REVIEW_SHA,
        approved_rows={r["id"]: r["content_sha256"] for r in new}, approval_count=16))
    guard_files = [BASELINE / "seal.json", BASELINE / "decision-seal.json", REVIEW, R38_TRAIN, R38_DEV,
                   PARENT / "run.py", PARENT / "protocol.json", PARENT / "training-prepared.jsonl",
                   PARENT / "validation-prepared.jsonl", OUT / "approval.json", OUT / "reviewed-training.jsonl"]
    frozen = {str(path.relative_to(ROOT)): sha(path) for path in guard_files}
    save(OUT / "protocol.json", dict(created_at=now(), steps=STEPS, lr=LR, seed=SEED, schedule=schedule,
        base_revision=parent["revision"], quantization="NF4 bf16", lora_rank=8, target_modules=["q_proj", "v_proj"],
        source_hashes=frozen, runner_sha256=sha(__import__("pathlib").Path(__file__)),
        replay_excluded=excluded, train_pool_counts={k: len(v) for k,v in pools.items()},
        decode=dict(do_sample=False, max_new_tokens=160), blind_test_used=False,
        gate=dict(min_net_improvement=2, no_lost_baseline_pass=True, no_new_critical_errors=True, old_loss_limit=0.02)))
    print("Approval and protocol saved. Loading pristine base...", flush=True)
    model, tokenizer, _ = helper.load_model()
    import torch
    import transformers
    train_rows = {r["id"]: (group, r) for group, pool in pools.items() for r in pool}
    prepared = {row_id: helper.tokenize_row(tokenizer, train_rows[row_id][1], train_rows[row_id][0])
                for row_id in sorted({i for batch in schedule for i in batch})}
    validation = [helper.tokenize_row(tokenizer, row, row.get("group", "new_r38_development")) for row in dev]
    helper.write_lines(OUT / "training-prepared.jsonl", prepared.values())
    helper.write_lines(OUT / "validation-prepared.jsonl", validation)
    before = helper.evaluate_losses(model, validation, torch)
    generate(model, tokenizer, dev, OUT / "before.jsonl", torch)
    original = {r["id"]: r["output_token_ids"] for r in lines(BASELINE / "generations.jsonl")}
    regenerated = {r["id"]: r["output_token_ids"] for r in lines(OUT / "before.jsonl") if r["id"] in original}
    if regenerated != original:
        raise RuntimeError(f"R38 base output differed on {[i for i in original if original[i] != regenerated.get(i)]}")
    save(OUT / "before-seal.json", dict(losses=before, baseline_r38_token_exact=True,
        files={n: sha(OUT / n) for n in ("protocol.json", "before.jsonl", "training-prepared.jsonl", "validation-prepared.jsonl")},
        device=torch.cuda.get_device_name(), torch_version=torch.__version__, transformers_version=transformers.__version__))
    for path, expected in frozen.items():
        assert sha(ROOT / path) == expected
    model = train(model, prepared, schedule, torch)
    after = helper.evaluate_losses(model, validation, torch)
    generate(model, tokenizer, dev, OUT / "after.jsonl", torch)
    save(OUT / "results.json", dict(steps=STEPS, before_loss=before, after_loss=after,
        old_loss_pass=all(after[k] <= before[k]*1.02 for k in before if k.startswith("old_")),
        new_loss_improved=after["new_r38_development"] < before["new_r38_development"],
        files={n: sha(OUT / n) for n in ("before-seal.json", "progress.jsonl", "after.jsonl",
                                         "adapter/adapter_model.safetensors", "optimizer.pt")},
        developer_generation_review_pending=True, blind_test_used=False))


if __name__ == "__main__":
    main()
