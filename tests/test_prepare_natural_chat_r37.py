import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PACKET = ROOT / "data/petlm/dialogue/xiaoman-natural-chat-r37"


def rows(name):
    return [json.loads(line) for line in (PACKET / name).read_text(encoding="utf-8").splitlines() if line]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_r37_packet_is_pending_and_hash_locked():
    manifest = json.loads((PACKET / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "pending_item_level_human_review_not_training"
    assert manifest["training_started"] is False
    assert manifest["candidate_count"] == 48
    assert manifest["planned_train_count"] == 36
    assert manifest["planned_development_count"] == 12
    assert manifest["internal_test_count"] == 16
    for name, expected in manifest["files"].items():
        assert sha(PACKET / name) == expected
    assert sha(ROOT / manifest["preparer"]["path"]) == manifest["preparer"]["sha256"]


def test_r37_rows_are_unique_pending_and_split_without_leakage():
    candidates = rows("candidates.pending.jsonl")
    decisions = rows("review-decisions.pending.jsonl")
    prompts = rows("internal-test.prompts.jsonl")
    split = json.loads((PACKET / "split.json").read_text(encoding="utf-8"))
    candidate_ids = {row["id"] for row in candidates}
    assert len(candidate_ids) == len(candidates) == 48
    assert all(row["review_status"] == "pending_item_level_human_review" for row in candidates)
    assert all(row["training_eligible"] is False for row in candidates)
    assert all(row["decision"] is None for row in decisions)
    assert {row["id"] for row in decisions} == candidate_ids
    assert set(split["train"]).isdisjoint(split["development"])
    assert set(split["train"]) | set(split["development"]) == candidate_ids
    assert set(split["internal_test"]) == {row["id"] for row in prompts}


def test_r37_training_plan_keeps_internal_test_sealed():
    plan = json.loads((PACKET / "training-plan.draft.json").read_text(encoding="utf-8"))
    assert plan["status"] == "blocked_until_item_level_human_review"
    assert plan["training_started"] is False
    assert plan["optimization"]["steps_per_block"] == 8
    assert plan["optimization"]["maximum_steps"] == 32
    assert plan["replay_data"]["minimum_fraction_per_update"] >= 0.5
    assert "once only" in plan["test_isolation"]
