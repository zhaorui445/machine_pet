"""Register the XiangShan innovation essay as pending validation review."""
import hashlib
import json
from pathlib import Path
import sys


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path: Path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha256(path: Path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    project = Path(sys.argv[1]).resolve()
    ledger = Path(sys.argv[2]).resolve()
    cycle = ledger / "data/petlm/experiments/foundation-chinese-quality-cycle-r1"
    batch = "xiangshan-innovation-validation-r1d"
    key = "xiangshan_innovation_validation_r1d"
    relative = f"data/petlm/experiments/foundation-chinese-quality-cycle-r1/{batch}"
    pilot = cycle / batch
    manifest_path = pilot / "manifest.json"
    review_path = pilot / "review.json"
    manifest = load(manifest_path)
    review = load(review_path)
    rows = review.get("rows", [])
    if manifest.get("status") != "pending_human_review" or review.get("status") != "pending_human_review":
        raise RuntimeError("XiangShan batch is not pending human review")
    if len(rows) != 3 or manifest.get("review_rows") != 3:
        raise RuntimeError("Unexpected XiangShan review row count")
    if any(row.get("split") != "validation" or row.get("human_decision") is not None
           or row.get("training_eligible") for row in rows):
        raise RuntimeError("Unexpected row state; refusing registration")
    audit = manifest.get("history_dedup_audit", {})
    if (audit.get("status") != "completed" or audit.get("parent_full_prefix_overlap_rows") != 0
            or audit.get("historical_fingerprint_overlap_rows") != 0):
        raise RuntimeError("Deduplication audit is incomplete or has overlaps")

    readiness_path = cycle / "corpus-readiness-r1.json"
    readiness = load(readiness_path)
    readiness.setdefault("pending_candidate_pilots", {})[key] = {
        "path": f"{relative}/manifest.json", "review_path": f"{relative}/review.md",
        "source": "OpenXiangShan/XiangShan-doc", "role": "validation_only",
        "rows": 3, "candidate_validation_tokens": 528, "license": "CC-BY-4.0",
        "status": "pending_human_review", "approved_tokens": 0, "training_started": False,
    }
    save(readiness_path, readiness)

    status_path = cycle / "cycle-status-r1.json"
    status = load(status_path)
    status.update(status="validation_candidate_pending_review_corpus_not_ready",
                  foundation_training_allowed=False, sft_allowed=False)
    status.setdefault("candidate_pilots", {})[key] = {
        "path": f"{relative}/manifest.json", "review_path": f"{relative}/review.md",
        "status": "pending_human_review", "training_source_groups": [],
        "independent_validation_source_groups": ["OpenXiangShan/XiangShan-doc"],
        "reviewed_rows": 0, "candidate_validation_rows": 3,
        "candidate_validation_tokens": 528, "approved_train_rows": 0,
        "approved_train_tokens": 0, "approved_validation_rows": 0,
        "approved_validation_tokens": 0, "candidate_pool_admitted": False,
        "training_ready": False, "training_started": False,
    }
    status.setdefault("artifacts", {})[key] = {
        "path": f"{relative}/manifest.json", "sha256": sha256(manifest_path),
    }
    status["artifacts"]["corpus_readiness_audit"]["sha256"] = sha256(readiness_path)
    status["next_action"] = (
        "Review the three displayed XiangShan essay excerpts individually for naturalness, context, privacy, "
        "and opinion/fact boundaries. They remain validation-only and excluded until approved; training remains blocked."
    )
    save(status_path, status)
    print(json.dumps({"registered": key, "rows": 3, "candidate_tokens": 528,
                      "approved_tokens_added": 0, "training_started": False}, ensure_ascii=False))


if __name__ == "__main__":
    main()
