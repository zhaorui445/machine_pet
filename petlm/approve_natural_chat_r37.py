"""Record explicit R37 item approval and create immutable train/development snapshots."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PACKET = ROOT / "data/petlm/dialogue/xiaoman-natural-chat-r37"
REVIEWER = "reviewer-001"
SIGNATURE = "ZR"
STATEMENT = "审核通过，承接自然，没有虚构细节和无关建议"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    approved_manifest = PACKET / "approved-manifest.json"
    if approved_manifest.exists():
        raise FileExistsError(f"{approved_manifest} already exists; approval records are immutable")
    manifest = read_json(PACKET / "manifest.json")
    if manifest["status"] != "pending_item_level_human_review_not_training" or manifest["training_started"]:
        raise RuntimeError("R37 packet is not in the pending, untrained state")
    for name, expected in manifest["files"].items():
        if sha(PACKET / name) != expected:
            raise RuntimeError(f"Review packet file changed: {name}")
    if sha(ROOT / manifest["preparer"]["path"]) != manifest["preparer"]["sha256"]:
        raise RuntimeError("R37 preparer changed after packet creation")

    candidates = read_jsonl(PACKET / "candidates.pending.jsonl")
    pending = read_jsonl(PACKET / "review-decisions.pending.jsonl")
    split = read_json(PACKET / "split.json")
    if len(candidates) != 48 or [row["id"] for row in candidates] != [row["id"] for row in pending]:
        raise RuntimeError("Candidate and review-decision rows do not match")
    if set(split["train"]) | set(split["development"]) != {row["id"] for row in candidates}:
        raise RuntimeError("Frozen split does not cover all candidates")

    reviewed_at = datetime.now(timezone(timedelta(hours=8), "Asia/Shanghai")).replace(microsecond=0).isoformat()
    decisions = [dict(id=row["id"], content_sha256=row["content_sha256"], decision="approved",
                      reviewer=REVIEWER, reviewer_signature=SIGNATURE, reviewed_at=reviewed_at,
                      note=STATEMENT) for row in candidates]
    write_jsonl(PACKET / "review-decisions.approved.jsonl", decisions)
    approval = dict(
        kind="xiaoman_natural_chat_r37_item_approval_v1", status="all_48_approved",
        reviewer=REVIEWER, reviewer_signature=SIGNATURE, reviewed_at=reviewed_at,
        user_statement=STATEMENT, count=len(decisions),
        candidates_sha256=sha(PACKET / "candidates.pending.jsonl"),
        pending_decisions_sha256=sha(PACKET / "review-decisions.pending.jsonl"),
        approved_decisions_sha256=sha(PACKET / "review-decisions.approved.jsonl"),
        review_document_sha256=sha(PACKET / "REVIEW.md"), split_sha256=sha(PACKET / "split.json"),
        internal_test_read_or_used_for_approval=False, training_started=False)
    write_json(PACKET / "approval.json", approval)

    by_id = {row["id"]: row for row in candidates}
    train = []
    development = []
    for split_name, ids, destination in (
            ("train", split["train"], train), ("development", split["development"], development)):
        for row_id in ids:
            row = dict(by_id[row_id])
            row.update(review_status="approved_item_level_by_project_reviewer",
                       reviewer=REVIEWER, reviewer_signature=SIGNATURE, reviewed_at=reviewed_at,
                       split=split_name, training_eligible=split_name == "train")
            destination.append(row)
    write_jsonl(PACKET / "train.approved.jsonl", train)
    write_jsonl(PACKET / "development.approved.jsonl", development)
    frozen = dict(
        kind="xiaoman_natural_chat_r37_approved_snapshot_v1", status="approved_snapshot_frozen_training_not_started",
        approval_sha256=sha(PACKET / "approval.json"), candidate_count=48,
        train_count=len(train), development_count=len(development), internal_test_count=16,
        files={name: sha(PACKET / name) for name in (
            "candidates.pending.jsonl", "review-decisions.approved.jsonl", "approval.json", "split.json",
            "train.approved.jsonl", "development.approved.jsonl", "internal-test.prompts.jsonl",
            "internal-test.answer-key.jsonl", "training-plan.draft.json")},
        isolation="Internal test is evaluation-only and was not read when creating approved train/development snapshots.",
        training_started=False)
    write_json(approved_manifest, frozen)
    print(json.dumps({key: value for key, value in frozen.items() if key != "files"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
