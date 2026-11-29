"""Run the approved R46 intent comparison with paired training examples."""
from collections import Counter
from pathlib import Path
import random

from petlm import train_r38_repair as shared
from petlm.train_r44_first_block import generate, reviewed as parse_review
from petlm.evaluate_natural_chat_r38 import ROOT, SYSTEM, now, read, save, sha

DIALOGUE = ROOT / "data/petlm/dialogue"
R46 = DIALOGUE / "xiaoman-r46-intent-candidates"
CASES = DIALOGUE / "xiaoman-r46-intent-development" / "cases.json"
BASELINE = ROOT / "data/petlm/experiments/xiaoman-r46-untrained-baseline"
OUT = BASELINE.with_name("xiaoman-r46-first-block")
PARENT = shared.PARENT
STEPS = 4
LIMIT = 192
SEED = 20261127

APPROVED_FILES = {
    R46 / "REVIEW.md": "ca158e48d5804c0e7bdaced4bef87b6c6ef39a1aa40882f288430b6d584cc22f",
    R46 / "candidates.pending.jsonl": "50365fcb2e7d43d90a99d9c0568e3e74d4628d59ac5993814e6e61a471f0f45a",
}

REPLAY_IDS = (
    ("XM-SYN-R1-132", "XM-SYN-R1-133", "XR3-S01-pending"),
    ("XM-SYN-R1-122", "XM-SYN-R1-105", "XR3-S02-failed"),
    ("XM-SYN-R1-129", "XM-SYN-R1-093", "XR3-S03-success"),
    ("XM-SYN-R1-134", "XM-SYN-R1-081", "XR3-S04-pending"),
)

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
    review_text = (R46 / "REVIEW.md").read_text(encoding="utf-8")
    # The review uses an ideographic indentation for continued Markdown lines.
    # Parse rendered text without changing the original reviewed file.
    import tempfile
    with tempfile.TemporaryDirectory(dir=R46) as folder:
        normalized = Path(folder) / "REVIEW.md"
        normalized.write_text(review_text.replace("\n　", "\n  "), encoding="utf-8")
        new = parse_review(normalized, "R46-S", 16)
    candidates = shared.lines(R46 / "candidates.pending.jsonl")
    if [row["id"] for row in candidates] != list(new):
        raise ValueError("Review and dataset have different IDs")
    for row in candidates:
        if row["messages"] != new[row["id"]]["messages"]:
            raise ValueError(f"Review and candidate disagree for {row['id']}")
    for missing, ready in zip(candidates[::2], candidates[1::2]):
        if (missing["pair"] != ready["pair"] or missing["messages"][:2] != ready["messages"][:2]
                or (missing["group"], ready["group"]) != ("缺原文", "直接交付")):
            raise ValueError("Invalid paired examples")
    development = []
    for case in read(CASES):
        history = [m for user, answer in case["history"]
                   for m in (dict(role="user", content=user), dict(role="assistant", content=answer))]
        development.append(dict(id=case["id"], group=case["group"],
                                messages=[*history, dict(role="user", content=case["user"])]))
    if list(previous_outputs) != [row["id"] for row in development]:
        raise ValueError("R46 IDs differ from recorded untrained baseline")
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
    # Keep both halves of each pair in the same update. One pass over the approved set.
    for i, replay in enumerate(REPLAY_IDS):
        batch = [row["id"] for row in candidates[i * 4:i * 4 + 4]] + list(replay)
        rng.shuffle(batch)
        schedule.append(batch)
    rows = {identifier: (new | old_pool)[identifier] for batch in schedule for identifier in batch}
    if len(rows) != STEPS * 7 or set(rows) & {r["id"] for r in eval_rows}:
        raise ValueError("Repeated or leaked training IDs")
    signatures = [shared.signature(row) for row in new.values()]
    if len(signatures) != len(set(signatures)):
        raise ValueError("Duplicate approved user context")
    similarities = {r["id"]: round(overlap(r), 6) for r in (new | rows).values()}
    if max(similarities.values()) >= 0.86:
        raise ValueError(f"Training text too similar to evaluation: {similarities}")
    return parent_protocol, new, rows, schedule, eval_rows, old_dev, similarities, previous_outputs

def main():
    helper = shared.module(PARENT / "run.py")
    parent, new, rows, schedule, evaluation, old_dev, similarity, previous_outputs = prepare(helper)
    snapshot = {
        "statement": "R46审核通过",
        "source": "当前项目对话",
        "recorded_at": now(),
        "review_files_sha256": {str(p.relative_to(ROOT)): digest for p, digest in APPROVED_FILES.items()
                                if p.name == "REVIEW.md"},
        "approved_count": len(new),
        "approved_rows": {key: row["content_sha256"] for key, row in new.items()},
    }
    paths = {Path(__file__), Path(shared.__file__), Path(generate.__code__.co_filename), CASES, *APPROVED_FILES, BASELINE / "seal.json",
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
                               primary_case_ids=["R46-D01", "R46-D02"],
                               both_primary_cases_pass=True,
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
    save(OUT / "before-seal.json", dict(loss=before_loss, previous_r46_deviations=deviations,
        files={name: sha(OUT / name) for name in ("before.jsonl", "protocol.json",
                    "approval.json", "approved-dialogues.jsonl", "training-prepared.jsonl")}))
    if deviations:
        raise RuntimeError(f"Untrained outputs do not match the sealed baseline: {deviations}")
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
