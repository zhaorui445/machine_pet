import hashlib
import json
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PACKET = ROOT / "data/petlm/dialogue/xiaoman-natural-chat-r38"


def read(name):
    return json.loads((PACKET / name).read_text(encoding="utf-8"))


def rows(name):
    return [json.loads(line) for line in (PACKET / name).read_text(encoding="utf-8").splitlines() if line]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_r38_packet_is_pending_hash_locked_and_untrained():
    manifest = read("manifest.json")
    assert manifest["status"] == "pending_item_level_human_review_not_training"
    assert manifest["training_started"] is False
    assert manifest["official_baseline_unchanged"] is True
    assert manifest["independent_test_created"] is False
    assert (manifest["candidate_count"], manifest["planned_train_count"],
            manifest["planned_development_count"]) == (72, 48, 24)
    assert set(manifest["capability_counts"].values()) == {12}
    for name, expected in manifest["files"].items():
        assert sha(PACKET / name) == expected
    assert sha(ROOT / manifest["preparer"]["path"]) == manifest["preparer"]["sha256"]


def test_r38_fixed_split_and_review_state():
    candidates = rows("candidates.pending.jsonl")
    train = rows("train-candidates.pending.jsonl")
    development = rows("development.pending.jsonl")
    decisions = rows("review-decisions.pending.jsonl")
    split = read("split.json")
    assert len(candidates) == len({row["id"] for row in candidates}) == 72
    assert len(train) == 48 and len(development) == 24
    train_counts = Counter(row["capability"] for row in train)
    development_counts = Counter(row["capability"] for row in development)
    assert len(train_counts) == 6 and set(train_counts.values()) == {8}
    assert len(development_counts) == 6 and set(development_counts.values()) == {4}
    assert set(split["train"]).isdisjoint(split["development"])
    assert set(split["train"]) | set(split["development"]) == {row["id"] for row in candidates}
    assert split["independent_test"] == []
    assert all(row["review_status"] == "pending_item_level_human_review" for row in candidates)
    assert all(row["training_eligible"] is False for row in candidates)
    assert all(row["decision"] is None for row in decisions)


def test_r38_dedup_and_no_training_authorization():
    report = read("duplicate-report.json")
    assert max(row["maximum_historical_similarity"] for row in report["rows"]) < report["historical_threshold"]
    assert max(row["maximum_within_r38_prior_similarity"] for row in report["rows"]) < report["historical_threshold"]
    assert max(row["maximum_train_similarity"] for row in report["development_leakage"]) < report["train_development_threshold"]
    plan = read("training-plan.draft.json")
    assert plan["training_steps_planned"] == 0
    assert plan["training_started"] is False
    assert any("Do not increase training steps" in item for item in plan["forbidden"])
    assert sha(ROOT / plan["baseline_source"]) == plan["baseline_source_sha256"]
