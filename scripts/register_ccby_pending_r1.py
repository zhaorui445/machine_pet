import hashlib
import json
from pathlib import Path
import sys


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path: Path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    project = Path(sys.argv[1]).resolve()
    cycle = project / "data/petlm/experiments/foundation-chinese-quality-cycle-r1"
    pilot = cycle / "github-ccby-pilot-r1"
    manifest = load(pilot / "manifest.json")
    review = load(pilot / "review.json")
    if manifest["status"] != "pending_human_review" or any(row.get("human_decision") for row in review["rows"]):
        raise RuntimeError("Pilot is not a clean pending-human-review snapshot")
    if manifest["training_started"] or manifest["training_ready"]:
        raise RuntimeError("Unexpected training state in candidate pilot")
    train_rows = [row for row in review["rows"] if row["split"] == "train"]
    validation_rows = [row for row in review["rows"] if row["split"] == "validation"]
    pending = {
        "path": "data/petlm/experiments/foundation-chinese-quality-cycle-r1/github-ccby-pilot-r1/manifest.json",
        "review_path": "data/petlm/experiments/foundation-chinese-quality-cycle-r1/github-ccby-pilot-r1/review.md",
        "status": "pending_human_review_not_admitted",
        "source_roles_fixed": True,
        "training_source_groups": sorted({row["source_group"] for row in train_rows}),
        "validation_source_groups": sorted({row["source_group"] for row in validation_rows}),
        "candidate_train_rows": len(train_rows),
        "candidate_train_tokens": sum(int(row["tokens_with_eos"]) for row in train_rows),
        "candidate_validation_rows": len(validation_rows),
        "candidate_validation_tokens": sum(int(row["tokens_with_eos"]) for row in validation_rows),
        "approved_rows": 0,
        "candidate_pool_admitted": False,
        "training_ready": False,
        "training_started": False,
    }
    readiness_path = cycle / "corpus-readiness-r1.json"
    readiness = load(readiness_path)
    readiness["pending_candidate_pilots"] = readiness.get("pending_candidate_pilots", {})
    readiness["pending_candidate_pilots"]["github_ccby_pilot_r1"] = pending
    readiness["updated_date"] = "2026-11-17"
    readiness["training_ready"] = False
    save(readiness_path, readiness)

    status_path = cycle / "cycle-status-r1.json"
    status = load(status_path)
    status.setdefault("candidate_pilots", {})["github_ccby_pilot_r1"] = pending
    status["foundation_training_allowed"] = False
    status["sft_allowed"] = False
    status.setdefault("artifacts", {})["github_ccby_pilot_r1"] = {
        "path": "data/petlm/experiments/foundation-chinese-quality-cycle-r1/github-ccby-pilot-r1/manifest.json",
        "sha256": digest(pilot / "manifest.json"),
    }
    status["artifacts"]["corpus_readiness_audit"]["sha256"] = digest(readiness_path)
    status["next_action"] = (
        "Review the 36-row CC BY 4.0 source-diverse pilot individually. Only individually passed rows may be counted; "
        "the remaining corpus gates still block foundation training. Continue discovering additional clearly licensed publishers."
    )
    save(status_path, status)
    print(json.dumps({"pending_rows": len(review["rows"]), "train_tokens_pending": pending["candidate_train_tokens"],
        "validation_tokens_pending": pending["candidate_validation_tokens"], "training_ready": False,
        "training_started": False}, ensure_ascii=False))


if __name__ == "__main__":
    main()
