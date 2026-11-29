"""Run the one approved R44 LoRA block and record matched development outputs."""
from collections import Counter
import json
from pathlib import Path
import random
import re

from petlm import train_r38_repair as shared
from petlm.evaluate_natural_chat_r38 import ROOT, SYSTEM, now, read, save, sha

DIALOGUE = ROOT / "data/petlm/dialogue"
R40 = DIALOGUE / "xiaoman-r40-casual-candidates" / "REVIEW.md"
R44 = DIALOGUE / "xiaoman-r44-dialogue-candidates"
CASES = DIALOGUE / "xiaoman-r44-dialogue-development" / "cases.json"
BASELINE = ROOT / "data/petlm/experiments/xiaoman-r44-untrained-baseline"
OUT = BASELINE.with_name("xiaoman-r44-first-block")
PARENT = shared.PARENT
STEPS = 4
LIMIT = 192
SEED = 20261127

APPROVED_FILES = {
    R40: "63ea302c058051e0b9e15aad333f121fb0bfe35dcbe1eb41226c33b54000386f",
    R44 / "REVIEW.md": "6100244b07684ceb5f379b53eed37fa11ac59f35bfd4692161d9648108ec2a48",
    R44 / "candidates.pending.jsonl": "bd1e1ae073239d9bd95279cbedb0eed6b08e6a91c1bab2de49f8eaccb0985a08",
}

REPLAY_IDS = (
    ("XM-SYN-R1-132", "XM-SYN-R1-133", "XR3-S01-pending"),
    ("XM-SYN-R1-122", "XM-SYN-R1-105", "XR3-S02-failed"),
    ("XM-SYN-R1-129", "XM-SYN-R1-093", "XR3-S03-success"),
    ("XM-SYN-R1-134", "XM-SYN-R1-081", "XR3-S04-pending"),
)

def reviewed(path, prefix, count):
    sections = re.split(rf"(?m)^## ({prefix}\d{{2}}) · ([^\n]+)\n", path.read_text(encoding="utf-8"))
    rows = {}
    roles = {"用户": "user", "助手": "assistant", "待审核末答": "assistant"}
    for identifier, group, body in zip(sections[1::3], sections[2::3], sections[3::3]):
        messages = []
        for line in body.splitlines():
            marked = re.fullmatch(r"(?:- )?(用户|助手|待审核末答)　(.+)", line)
            if marked:
                messages.append(dict(role=roles[marked[1]], content=marked[2].rstrip()))
            elif line.startswith("  ") and messages:
                messages[-1]["content"] += "\n" + line.strip()
        if [m["role"] for m in messages] != ["user", "assistant"] * 2:
            raise ValueError(f"Unexpected roles in {identifier}")
        if identifier in rows:
            raise ValueError(f"Duplicate {identifier}")
        rows[identifier] = dict(id=identifier, group=group, messages=messages,
                                content_sha256=shared.digest(messages))
    if list(rows) != [f"{prefix}{n:02d}" for n in range(1, count + 1)]:
        raise ValueError(f"Unexpected review IDs: {path}")
    return rows

def verify_base_record():
    seal = read(BASELINE / "seal.json")
    for name, digest in seal["files"].items():
        if sha(BASELINE / name) != digest:
            raise ValueError(f"Untrained baseline content changed: {name}")
    protocol = read(BASELINE / "protocol.json")
    for name, digest in protocol["inputs_sha256"].items():
        if sha(ROOT / name) != digest:
            raise ValueError(f"Baseline input changed: {name}")
    if protocol["max_new_tokens"] != LIMIT or protocol["system"] != SYSTEM or protocol["do_sample"]:
        raise ValueError("Unmatched baseline generation settings")
    previous_outputs = {row["id"]: row for row in shared.lines(BASELINE / "outputs.jsonl")}
    if len(previous_outputs) != seal["count"] or seal["training_steps"] != 0:
        raise ValueError("Unexpected baseline record")
    return previous_outputs

def prepare(helper):
    for path, expected in APPROVED_FILES.items():
        if sha(path) != expected:
            raise ValueError(f"Reviewed text has changed: {path}")
    parent_protocol = helper.verify_protocol()
    helper.verify_old_approvals()
    previous_outputs = verify_base_record()
    new = reviewed(R40, "R40-S", 18) | reviewed(R44 / "REVIEW.md", "R44-S", 12)
    for row in shared.lines(R44 / "candidates.pending.jsonl"):
        if row["messages"] != new[row["id"]]["messages"]:
            raise ValueError(f"Review and candidate disagree for {row['id']}")
    development = []
    for case in read(CASES):
        history = [m for user, answer in case["history"]
                   for m in (dict(role="user", content=user), dict(role="assistant", content=answer))]
        development.append(dict(id=case["id"], group=case["group"],
                                messages=[*history, dict(role="user", content=case["user"])]))
    if list(previous_outputs) != [row["id"] for row in development]:
        raise ValueError("R44 IDs differ from recorded untrained baseline")
    old_dev = [row for row in shared.lines(PARENT / "validation-prepared.jsonl")
               if row["group"] in ("old_natural_development", "old_receipt_development")]
    if Counter(row["group"] for row in old_dev) != {"old_natural_development": 30, "old_receipt_development": 9}:
        raise ValueError("Old abilities set changed")
    eval_rows = development + [dict(row, messages=row["messages"][:-1]) for row in old_dev]
    eval_signatures = [shared.signature(r) for r in eval_rows]

    def overlap(row):
        return max(shared.similarity(shared.signature(row), other) for other in eval_signatures)

    old_pool = {row["id"]: row for row in shared.lines(PARENT / "training-prepared.jsonl")
                if row["group"] in ("old_natural_replay", "old_receipt_replay")}
    rng = random.Random(SEED)
    casual = rng.sample([f"R40-S{i:02d}" for i in range(1, 13)] + ["R44-S01", "R44-S02", "R44-S03"], STEPS)
    clarify = rng.sample([f"R40-S{i:02d}" for i in range(13, 19)] + ["R44-S04", "R44-S05"], STEPS)
    # Cover omission, strict format, pending status and a confirmed update once.
    other = ["R44-S07", "R44-S08", "R44-S10", "R44-S11"]
    schedule = []
    for i, replay in enumerate(REPLAY_IDS):
        batch = [casual[i], clarify[i], other[i], *replay]
        rng.shuffle(batch)
        schedule.append(batch)
    rows = {identifier: (new | old_pool)[identifier] for batch in schedule for identifier in batch}
    if len(rows) != STEPS * 6 or set(rows) & {r["id"] for r in eval_rows}:
        raise ValueError("Repeated or leaked training IDs")
    signatures = [shared.signature(row) for row in new.values()]
    if len(signatures) != len(set(signatures)):
        raise ValueError("Duplicate approved user context")
    similarities = {r["id"]: round(overlap(r), 6) for r in (new | rows).values()}
    if max(similarities.values()) >= 0.86:
        raise ValueError(f"Training text too similar to evaluation: {similarities}")
    return parent_protocol, new, rows, schedule, eval_rows, old_dev, similarities, previous_outputs

def generate(model, tokenizer, rows, destination, torch):
    model.eval()
    eos = model.generation_config.eos_token_id
    eos_ids = {eos} if isinstance(eos, int) else set(eos)
    generations = {}
    with destination.open("x", encoding="utf-8") as file, torch.inference_mode():
        for index, row in enumerate(rows, 1):
            prompt = tokenizer.apply_chat_template([dict(role="system", content=SYSTEM), *row["messages"]],
                add_generation_prompt=True, tokenize=True, return_tensors="pt").to("cuda")
            generated = model.generate(input_ids=prompt, attention_mask=torch.ones_like(prompt),
                do_sample=False, temperature=None, top_p=None, top_k=None, max_new_tokens=LIMIT,
                use_cache=True, pad_token_id=tokenizer.eos_token_id)
            tokens = generated[0, prompt.shape[1]:].tolist()
            text = tokenizer.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False).strip()
            record = dict(id=row["id"], group=row["group"], answer=text,
                          stop="stop" if tokens and tokens[-1] in eos_ids else "length")
            generations[row["id"]] = record
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
            file.flush()
            if index == len(rows) or index % 10 == 0:
                print(f"{destination.stem}: {index}/{len(rows)}", flush=True)
    return generations

def main():
    helper = shared.module(PARENT / "run.py")
    parent, new, rows, schedule, evaluation, old_dev, similarity, previous_outputs = prepare(helper)
    snapshot = {
        "statement": "两份文件审核通过",
        "source": "当前项目对话",
        "recorded_at": now(),
        "review_files_sha256": {str(p.relative_to(ROOT)): digest for p, digest in APPROVED_FILES.items()
                                if p.name == "REVIEW.md"},
        "approved_count": len(new),
        "approved_rows": {key: row["content_sha256"] for key, row in new.items()},
    }
    paths = {Path(__file__), Path(shared.__file__), CASES, *APPROVED_FILES, BASELINE / "seal.json",
             BASELINE / "protocol.json", BASELINE / "outputs.jsonl", PARENT / "run.py",
             PARENT / "protocol.json", PARENT / "training-prepared.jsonl", PARENT / "validation-prepared.jsonl",
             helper.R1 / "run.py", helper.R1 / "base-source.json"}
    frozen = {str(p.resolve().relative_to(ROOT)): sha(p) for p in sorted(paths)}
    OUT.mkdir()
    save(OUT / "approval.json", snapshot)
    helper.write_lines(OUT / "approved-dialogues.jsonl", new.values())
    save(OUT / "protocol.json", dict(created_at=now(), base=parent["model"], revision=parent["revision"],
        base_usage="Verified offline base loaded into an isolated process; original weight files read-only",
        steps=STEPS, learning_rate=shared.LR, seed=SEED,
        lora=dict(rank=8, alpha=16, dropout=0.05, targets=["q_proj", "v_proj"]),
        schedule=schedule, evaluation_ids=[r["id"] for r in evaluation], matched_system=SYSTEM,
        max_new_tokens=LIMIT, do_sample=False, supervision="last assistant answer and EOS only",
        overlap_max=similarity, inputs_sha256=frozen, blind_test_used=False,
        continuation_gate=dict(net_current_development_gain_at_least=2,
                               new_or_old_preexisting_passes_preserved=True,
                               new_critical_regressions=0)))
    print("Approval and block protocol sealed. Loading the local base.", flush=True)
    model, tokenizer, _ = helper.load_model()
    import torch
    torch.manual_seed(SEED)
    if getattr(model, "peft_config", None) or helper.SYSTEM != SYSTEM:
        raise RuntimeError("Unexpected model at the start of the block")
    prepared = {key: helper.tokenize_row(tokenizer, row, row["group"]) for key, row in rows.items()}
    helper.write_lines(OUT / "training-prepared.jsonl", prepared.values())
    before_loss = helper.evaluate_losses(model, old_dev, torch)
    before = generate(model, tokenizer, evaluation, OUT / "before.jsonl", torch)
    deviations = [key for key, prior in previous_outputs.items()
                  if (prior["answer"], prior["stop"]) != (before[key]["answer"], before[key]["stop"])]
    save(OUT / "before-seal.json", dict(loss=before_loss, previous_r44_deviations=deviations,
        files={name: sha(OUT / name) for name in ("before.jsonl", "protocol.json",
                    "approval.json", "approved-dialogues.jsonl", "training-prepared.jsonl")}))
    for name, expected in frozen.items():
        if sha(ROOT / name) != expected:
            raise RuntimeError(f"Input changed before training: {name}")
    shared.OUT = OUT
    shared.STEPS = STEPS
    model = shared.train(model, prepared, schedule, torch)
    after_loss = helper.evaluate_losses(model, old_dev, torch)
    after = generate(model, tokenizer, evaluation, OUT / "after.jsonl", torch)
    artifacts = ("before-seal.json", "after.jsonl", "progress.jsonl", "adapter/adapter_model.safetensors",
                 "adapter/adapter_config.json", "optimizer.pt")
    save(OUT / "results.json", dict(steps=STEPS, rows=len(evaluation), updated_parameters="LoRA",
        before_loss=before_loss, after_loss=after_loss, blind_test_used=False,
        changed_answers=[key for key in before if before[key]["answer"] != after[key]["answer"]],
        files={name: sha(OUT / name) for name in artifacts}))
    print("First block complete. Results await development scoring.", flush=True)

if __name__ == "__main__":
    main()
