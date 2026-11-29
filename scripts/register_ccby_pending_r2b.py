import hashlib
import json
from pathlib import Path
import sys


def digest(path: Path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path: Path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    project = Path(sys.argv[1]).resolve()
    cycle = project / "data/petlm/experiments/foundation-chinese-quality-cycle-r1"
    pilot = cycle / "github-ccby-pilot-r2b"
    manifest = load(pilot / "manifest.json")
    review = load(pilot / "review.json")
    if manifest["status"] != "pending_human_review" or any(row.get("human_decision") for row in review["rows"]):
        raise RuntimeError("Unexpected review state")
    train = [row for row in review["rows"] if row["split"] == "train"]
    validation = [row for row in review["rows"] if row["split"] == "validation"]
    item = {
        "path": "data/petlm/experiments/foundation-chinese-quality-cycle-r1/github-ccby-pilot-r2b/manifest.json",
        "review_path": "data/petlm/experiments/foundation-chinese-quality-cycle-r1/github-ccby-pilot-r2b/review.md",
        "status": "pending_human_review_not_admitted", "source_roles_fixed": True,
        "training_source_groups": sorted({row["source_group"] for row in train}),
        "validation_source_groups": sorted({row["source_group"] for row in validation}),
        "candidate_train_rows": len(train),
        "candidate_train_tokens": sum(int(row["tokens_with_eos"]) for row in train),
        "candidate_validation_rows": len(validation),
        "candidate_validation_tokens": sum(int(row["tokens_with_eos"]) for row in validation),
        "historical_overlap_rows_excluded_before_display": manifest["historical_rows_excluded_before_display"],
        "approved_rows": 0, "candidate_pool_admitted": False,
        "training_ready": False, "training_started": False,
    }
    readiness_path = cycle / "corpus-readiness-r1.json"
    readiness = load(readiness_path)
    readiness.setdefault("pending_candidate_pilots", {})["github_ccby_pilot_r2b"] = item
    readiness["updated_date"] = "2026-11-18"
    readiness["training_ready"] = False
    save(readiness_path, readiness)
    status_path = cycle / "cycle-status-r1.json"
    status = load(status_path)
    status.setdefault("candidate_pilots", {})["github_ccby_pilot_r2b"] = item
    status["foundation_training_allowed"] = False
    status["sft_allowed"] = False
    status.setdefault("artifacts", {})["github_ccby_pilot_r2b"] = {
        "path": "data/petlm/experiments/foundation-chinese-quality-cycle-r1/github-ccby-pilot-r2b/manifest.json",
        "sha256": digest(pilot / "manifest.json"),
    }
    status["artifacts"]["corpus_readiness_audit"]["sha256"] = digest(readiness_path)
    status["next_action"] = (
        "Human-review the fresh 21-row CC BY 4.0 pilot. Only individually approved rows may count; "
        "the remaining corpus gates still block training. Continue finding distinct, clearly licensed validation publishers."
    )
    save(status_path, status)
    print(json.dumps({"pending_rows": len(review["rows"]), "pending_train_tokens": item["candidate_train_tokens"],
        "pending_validation_tokens": item["candidate_validation_tokens"], "approved_rows": 0,
        "training_ready": False, "training_started": False}, ensure_ascii=False))


if __name__ == "__main__":
    main()
