"""One offline, four-update comparison for the eight approved R39 dialogues."""
from collections import Counter
from pathlib import Path
import random
import re

from petlm import train_r38_repair as previous
from petlm.evaluate_natural_chat_r38 import ROOT, SYSTEM, now, read, save, sha


DIALOGUE = ROOT / "data/petlm/dialogue/xiaoman-r39-generation-candidates"
REVIEW = DIALOGUE / "REVIEW.md"
DEVELOPMENT = DIALOGUE / "DEVELOPMENT.md"
REVIEW_SHA = "7c316944f9c2c8a2e693d2b003e1a1df038171da45d7cd297ae0a8bbf6b37cbb"
OUT = previous.OUT.with_name("xiaoman-r39-generation-trial")
PARENT = previous.PARENT
STEPS = 4
SEED = 20261127


def dialogue(path, prefix):
    sections = re.split(rf"(?m)^## ({prefix}\d{{2}}) · .+\n", path.read_text(encoding="utf-8"))
    rows = []
    for row_id, body in zip(sections[1::2], sections[2::2]):
        turns = re.findall(r"(?m)^(用户|助手)　(.+)$", body)
        if [role for role, _ in turns] != ["用户", "助手"] * 2:
            raise ValueError(f"Invalid dialogue: {row_id}")
        messages = [dict(role="user" if role == "用户" else "assistant", content=text)
                    for role, text in turns]
        rows.append(dict(id=row_id, messages=messages, content_sha256=previous.digest(messages),
                         group="drafting" if len(rows) < 4 else "casual_chat"))
    if [row["id"] for row in rows] != [f"{prefix}{i:02d}" for i in range(1, 9)]:
        raise ValueError(f"Invalid case set: {path}")
    return rows


def prepare(helper):
    if sha(REVIEW) != REVIEW_SHA:
        raise ValueError("Approved review text changed")
    parent = helper.verify_protocol()
    helper.verify_old_approvals()
    new = dialogue(REVIEW, "R39-S")
    dev = dialogue(DEVELOPMENT, "R39-G")
    dev = [dict(row, group="r39_" + row["group"]) for row in dev]
    old = [r for r in previous.lines(PARENT / "validation-prepared.jsonl")
           if r["group"].startswith("old_")]
    assert Counter(r["group"] for r in old) == {"old_natural_development": 30, "old_receipt_development": 9}
    prior_development = previous.lines(previous.R38_DEV)
    evaluated = old + dev + prior_development
    signatures = [previous.signature(row) for row in evaluated]

    def near(row):
        signature = previous.signature(row)
        return max(previous.similarity(signature, other) for other in signatures)

    similarities = {row["id"]: near(row) for row in new}
    if max(similarities.values()) >= 0.86:
        raise ValueError("New training row overlaps known development material")
    replay = [r for r in previous.lines(PARENT / "training-prepared.jsonl")
              if r["group"] in ("old_natural_replay", "old_receipt_replay") and near(r) < .86]
    rng = random.Random(SEED)
    drafts, casual = [rng.sample([row for row in new if row["group"] == group], STEPS)
                      for group in ("drafting", "casual_chat")]
    naturals = rng.sample([row for row in replay if row["group"] == "old_natural_replay"], 2 * STEPS)
    receipts = rng.sample([row for row in replay if row["group"] == "old_receipt_replay"], 2 * STEPS)
    schedule = []
    for i in range(STEPS):
        batch = [drafts[i], casual[i], *naturals[i * 2:i * 2 + 2], *receipts[i * 2:i * 2 + 2]]
        rng.shuffle(batch)
        schedule.append([r["id"] for r in batch])
    rows = {r["id"]: r for r in new + naturals + receipts}
    assert Counter(row_id for batch in schedule for row_id in batch) == Counter(rows.keys())
    assert not rows.keys() & {r["id"] for r in evaluated}
    return parent, new, dev + old, rows, schedule, similarities


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    helper = previous.module(PARENT / "run.py")
    parent, new, validation, rows, schedule, similarities = prepare(helper)
    paths = [REVIEW, DEVELOPMENT, Path(__file__), Path(previous.__file__), PARENT / "run.py",
             PARENT / "protocol.json", PARENT / "training-prepared.jsonl",
             PARENT / "validation-prepared.jsonl", previous.R38_DEV]
    frozen = {str(path.resolve().relative_to(ROOT)): sha(path) for path in paths}
    OUT.mkdir()
    helper.write_lines(OUT / "approved-dialogues.jsonl", new)
    save(OUT / "protocol.json", dict(created_at=now(), approval=dict(statement="审核通过",
        source="current project chat", review_sha256=REVIEW_SHA,
        reviewed_rows={r["id"]: r["content_sha256"] for r in new}),
        base=parent["model"], revision=parent["revision"], prompt=SYSTEM,
        seed=SEED, steps=STEPS, lr=2e-5, lora=dict(r=8, alpha=16, dropout=0.05, targets=["q_proj", "v_proj"]),
        schedule=schedule, supervision="final reply and EOS", inputs=frozen,
        held_out_similarity=similarities, decode=dict(do_sample=False, max_new_tokens=160),
        dev_gate=dict(net_extra_passes=2, preserve_previous_passes=True, critical_old_regressions=0),
        blind_test_used=False))
    print("Protocol fixed. Loading the verified offline base...", flush=True)
    model, tokenizer, _ = helper.load_model()
    import torch

    if getattr(model, "peft_config", None) or helper.SYSTEM != SYSTEM:
        raise RuntimeError("Unexpected base configuration")
    prepared = {row_id: helper.tokenize_row(tokenizer, row, row["group"])
                for row_id, row in rows.items()}
    evaluation = [helper.tokenize_row(tokenizer, row, row["group"]) for row in validation]
    helper.write_lines(OUT / "training-prepared.jsonl", prepared.values())
    helper.write_lines(OUT / "evaluation-prepared.jsonl", evaluation)
    before_loss = helper.evaluate_losses(model, evaluation, torch)
    previous.generate(model, tokenizer, validation, OUT / "before.jsonl", torch)
    frozen_outputs = {name: sha(OUT / name) for name in
                      ("protocol.json", "before.jsonl", "training-prepared.jsonl", "evaluation-prepared.jsonl",
                       "approved-dialogues.jsonl")}
    save(OUT / "baseline-seal.json", dict(files=frozen_outputs, loss=before_loss))
    for path, expected in frozen.items():
        if sha(ROOT / path) != expected:
            raise RuntimeError(f"Trial input changed: {path}")
    previous.OUT = OUT
    previous.STEPS = STEPS
    model = previous.train(model, prepared, schedule, torch)
    after_loss = helper.evaluate_losses(model, evaluation, torch)
    previous.generate(model, tokenizer, validation, OUT / "after.jsonl", torch)
    save(OUT / "results.json", dict(steps=STEPS, before_loss=before_loss, after_loss=after_loss,
        count=len(evaluation), blind_test_used=False,
        files={n: sha(OUT / n) for n in ("baseline-seal.json", "progress.jsonl", "after.jsonl",
                                         "adapter/adapter_model.safetensors", "optimizer.pt")}))


if __name__ == "__main__":
    main()
