"""Run one approved R53 block with a sealed base comparison."""
from collections import Counter
from pathlib import Path
import random
import re

from petlm import train_r38_repair as shared
from petlm.train_r44_first_block import generate
from petlm.evaluate_natural_chat_r38 import ROOT, SYSTEM, now, read, save, sha

DIALOGUE = ROOT / "data/petlm/dialogue"
R53 = DIALOGUE / "xiaoman-r53-writing-candidates"
CASES = DIALOGUE / "xiaoman-r53-writing-development" / "cases.json"
OUT = ROOT / "data/petlm/experiments/xiaoman-r53-first-block"
PARENT = shared.PARENT
STEPS = 4
LIMIT = 192
SEED = 20261127

APPROVED_FILES = {
    R53 / "REVIEW.md": "25190797ed34957281d9850e47683d4bb9ed15c9117d271c8117301ee5bd7e14",
    R53 / "candidates.pending.jsonl": "7817cb6264ecef1c16b7d33e1e32f297e8ed1fe9260f37a3584fb88da77941a4",
}

REPLAY_IDS = (
    ("XM-SYN-R1-132", "XM-SYN-R1-133", "XR3-S01-pending"),
    ("XM-SYN-R1-122", "XM-SYN-R1-105", "XR3-S02-failed"),
    ("XM-SYN-R1-129", "XM-SYN-R1-093", "XR3-S03-success"),
    ("XM-SYN-R1-134", "XM-SYN-R1-081", "XR3-S04-pending"),
)

NEW_IDS = ((1, 5, 6), (2, 7, 11), (3, 8, 9), (4, 10, 12))


def prepare(helper):
    for path, expected in APPROVED_FILES.items():
        if sha(path) != expected:
            raise ValueError(f"Reviewed text has changed: {path}")
    manifest = read(R53 / "manifest.pending.json")
    if manifest["sha256"] != {path.name: digest for path, digest in APPROVED_FILES.items()}:
        raise ValueError("Review manifest differs from the approved files")
    parent_protocol = helper.verify_protocol()
    helper.verify_old_approvals()
    review_text = (R53 / "REVIEW.md").read_text(encoding="utf-8")
    sections = re.split(r"(?m)^## (R53-S[0-9]{2}) [^\n]+\n", review_text)
    candidates = shared.lines(R53 / "candidates.pending.jsonl")
    ids = [f"R53-S{i:02d}" for i in range(1, 13)]
    if sections[1::2] != ids or [row["id"] for row in candidates] != ids:
        raise ValueError("Unexpected candidate IDs")
    new = {}
    for row, section in zip(candidates, sections[2::2]):
        turns = re.findall(r"(?m)^\*\*(用户|小满|拟训练末答)\*\*　(.+)$", section)
        if [role for role, _ in turns] != ["用户", "小满", "用户", "拟训练末答"]:
            raise ValueError(f"Review is malformed: {row['id']}")
        messages = [dict(role="user" if role == "用户" else "assistant", content=content)
                    for role, content in turns]
        if row["messages"] != messages:
            raise ValueError(f"Review and candidate disagree for {row['id']}")
        new[row["id"]] = dict(row, status="human_review_pass", content_sha256=shared.digest(messages))
    development = []
    for case in read(CASES):
        history = [m for user, answer in case["history"]
                   for m in (dict(role="user", content=user), dict(role="assistant", content=answer))]
        development.append(dict(id=case["id"], group=case["group"],
                                messages=[*history, dict(role="user", content=case["user"])]))
    if [row["id"] for row in development] != [f"R53-D{i:02d}" for i in range(1, 13)]:
        raise ValueError("Unexpected R53 development IDs")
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
    schedule = []
    # Each step covers a missing-source example, a drafting example and approved replay.
    for selected, replay in zip(NEW_IDS, REPLAY_IDS):
        batch = [f"R53-S{i:02d}" for i in selected] + list(replay)
        rng.shuffle(batch)
        schedule.append(batch)
    rows = {identifier: (new | old_pool)[identifier] for batch in schedule for identifier in batch}
    if len(rows) != STEPS * 6 or not set(new) <= set(rows) or set(rows) & {r["id"] for r in eval_rows}:
        raise ValueError("Repeated or leaked training IDs")
    signatures = [shared.signature(row) for row in new.values()]
    if len(signatures) != len(set(signatures)):
        raise ValueError("Duplicate approved user context")
    similarities = {r["id"]: round(overlap(r), 6) for r in (new | rows).values()}
    if max(similarities.values()) >= 0.86:
        raise ValueError(f"Training text too similar to evaluation: {similarities}")
    return parent_protocol, new, rows, schedule, eval_rows, old_dev, similarities

def main():
    helper = shared.module(PARENT / "run.py")
    parent, new, rows, schedule, evaluation, old_dev, similarity = prepare(helper)
    snapshot = {
        "statement": "审核通过",
        "packet": "R53 writing candidates",
        "source": "当前项目对话",
        "recorded_at": now(),
        "review_files_sha256": {str(p.relative_to(ROOT)): digest for p, digest in APPROVED_FILES.items()
                                if p.name == "REVIEW.md"},
        "approved_count": len(new),
        "approved_rows": {key: row["content_sha256"] for key, row in new.items()},
    }
    paths = {Path(__file__), Path(shared.__file__), Path(generate.__code__.co_filename), CASES, *APPROVED_FILES, R53 / "manifest.pending.json", PARENT / "run.py",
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
                               missing_source_passes_required=4,
                               direct_drafting_passes_required=6,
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
    save(OUT / "before-seal.json", dict(loss=before_loss, training_steps=0, baseline_rows=len(before),
        files={name: sha(OUT / name) for name in ("before.jsonl", "protocol.json",
                    "approval.json", "approved-dialogues.jsonl", "training-prepared.jsonl")}))
    print("Untrained baseline sealed.", flush=True)
    for name, expected in frozen.items():
        if sha(ROOT / name) != expected:
            raise RuntimeError(f"Input changed before training: {name}")
    shared.OUT = OUT
    shared.STEPS = STEPS
    model = shared.train(model, prepared, schedule, torch)
    after_loss = helper.evaluate_losses(model, old_dev, torch)
    after = generate(model, tokenizer, evaluation, OUT / "after.jsonl", torch)
    for name, expected in frozen.items():
        if sha(ROOT / name) != expected:
            raise RuntimeError(f'Input changed during the comparison: {name}')
    artifacts = ("before-seal.json", "after.jsonl", "progress.jsonl", "adapter/adapter_model.safetensors",
                 "adapter/adapter_config.json", "optimizer.pt")
    save(OUT / "results.json", dict(steps=STEPS, rows=len(evaluation), updated_parameters="LoRA",
        before_loss=before_loss, after_loss=after_loss, blind_test_used=False,
        changed_answers=[key for key in before if before[key]["answer"] != after[key]["answer"]],
        files={name: sha(OUT / name) for name in artifacts}))
    print("First block complete. Results await development scoring.", flush=True)

if __name__ == "__main__":
    main()
