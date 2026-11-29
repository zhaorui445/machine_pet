import hashlib
import importlib.util
import json
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = ROOT / "data/petlm/experiments/xiaoman-qwen-natural-r37-blocks"
R37 = ROOT / "data/petlm/dialogue/xiaoman-natural-chat-r37"
RUNNER = EXPERIMENT / "run.py"


def load_runner():
    spec = importlib.util.spec_from_file_location("r37_block_runner", RUNNER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_approval_verification_never_opens_internal_test(monkeypatch):
    runner = load_runner()
    opened = []
    original_read = runner.read
    original_sha = runner.sha

    def guarded_read(path):
        opened.append(Path(path).name)
        return original_read(path)

    def guarded_sha(path):
        opened.append(Path(path).name)
        return original_sha(path)

    monkeypatch.setattr(runner, "read", guarded_read)
    monkeypatch.setattr(runner, "sha", guarded_sha)
    approved = runner.verify_approval()
    assert approved["internal_test_count"] == 16
    assert not any(name.startswith("internal-test.") for name in opened)


def test_prepared_split_and_fixed_sampling_protocol():
    protocol = read(EXPERIMENT / "protocol.json")
    training = rows(EXPERIMENT / "training-prepared.jsonl")
    validation = rows(EXPERIMENT / "validation-prepared.jsonl")
    schedule = read(EXPERIMENT / "schedule.json")
    manifest = read(R37 / "approved-manifest.json")

    assert (manifest["train_count"], manifest["development_count"],
            manifest["internal_test_count"]) == (36, 12, 16)
    assert Counter(row["group"] for row in validation) == {
        "new_natural_development": 12,
        "old_natural_development": 30,
        "old_receipt_development": 9,
    }
    training_by_id = {row["id"]: row["group"] for row in training}
    assert len(training_by_id) == len(training)
    assert len(schedule) == 32
    for expected_step, entry in enumerate(schedule, 1):
        assert entry["step"] == expected_step
        assert entry["block"] == (expected_step - 1) // 8 + 1
        assert len(entry["ids"]) == 6
        assert Counter(training_by_id[row_id] for row_id in entry["ids"]) == {
            "new_natural_train": 3,
            "old_natural_replay": 2,
            "old_receipt_replay": 1,
        }
    assert protocol["sampling_per_step"] == {
        "new_natural": 3,
        "old_natural_replay": 2,
        "old_receipt_replay": 1,
    }
    assert protocol["internal_test_read_or_used"] is False


def test_protocol_hash_locks_all_training_inputs():
    protocol = read(EXPERIMENT / "protocol.json")
    paths = {
        "r37_approved_manifest": R37 / "approved-manifest.json",
        "r37_train": R37 / "train.approved.jsonl",
        "r37_development": R37 / "development.approved.jsonl",
        "old_natural_approval": ROOT / "data/petlm/experiments/xiaoman-qwen-last-answer-r1/approval.json",
        "old_natural_candidates": ROOT / "data/petlm/dialogue/xiaoman-synthetic-sft-r1/candidates.jsonl",
        "old_receipt_approval": ROOT / "data/petlm/dialogue/xiaoman-receipts-sft-r3/review-approval.json",
        "old_receipt_candidates": ROOT / "data/petlm/dialogue/xiaoman-receipts-sft-r3/candidates.jsonl",
        "training_prepared": EXPERIMENT / "training-prepared.jsonl",
        "validation_prepared": EXPERIMENT / "validation-prepared.jsonl",
        "schedule": EXPERIMENT / "schedule.json",
        "runner": RUNNER,
    }
    for name, path in paths.items():
        assert sha(path) == protocol["files"][name]
