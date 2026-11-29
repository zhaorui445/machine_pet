"""Register the pinned Missing Semester Chinese validation sample as pending review."""
import hashlib
import json
from datetime import date
from pathlib import Path
import sys


BATCH = "missing-semester-cn-validation-r1d"
SOURCE = "missing-semester-cn/missing-semester-cn.github.io"


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path: Path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha256(path: Path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    root = Path(sys.argv[1]).resolve()
    cycle = root / "data/petlm/experiments/foundation-chinese-quality-cycle-r1"
    pilot = cycle / BATCH
    manifest_path = pilot / "manifest.json"
    manifest = load(manifest_path)
    review = load(pilot / "review.json")
    if manifest.get("status") != "pending_human_review" or review.get("status") != "pending_human_review":
        raise RuntimeError("Missing Semester batch is not pending review")
    rows = review.get("rows", [])
    if manifest.get("human_review_completed") or len(rows) != 20:
        raise RuntimeError("Expected exactly 20 unreviewed rows")
    if any(row.get("training_eligible") or row.get("split") != "validation" for row in rows):
        raise RuntimeError("Validation-only partition invariant failed")

    relative = f"data/petlm/experiments/foundation-chinese-quality-cycle-r1/{BATCH}"
    readiness_path = cycle / "corpus-readiness-r1.json"
    readiness = load(readiness_path)
    readiness.setdefault("pending_candidate_pilots", {})[BATCH] = {
        "path": f"{relative}/manifest.json", "source": SOURCE, "role": "validation_only",
        "rows": len(rows), "candidate_validation_tokens": manifest["candidate_validation_tokens_with_eos"],
        "license": "CC BY-NC-SA 4.0", "status": "pending_human_review", "approved_tokens": 0,
        "commercial_use_allowed": False, "training_started": False}
    readiness["updated_date"] = date.today().isoformat()
    save(readiness_path, readiness)

    status_path = cycle / "cycle-status-r1.json"
    status = load(status_path)
    status.update(status="validation_candidate_pending_review_corpus_not_ready",
        updated_date=date.today().isoformat(), foundation_training_allowed=False, sft_allowed=False)
    status.setdefault("candidate_pilots", {})[BATCH] = {
        "path": f"{relative}/manifest.json", "review_path": f"{relative}/review.md",
        "status": "pending_human_review", "training_source_groups": [],
        "independent_validation_source_groups": [SOURCE], "reviewed_rows": 0,
        "candidate_validation_rows": len(rows),
        "candidate_validation_tokens": manifest["candidate_validation_tokens_with_eos"],
        "approved_train_rows": 0, "approved_train_tokens": 0,
        "approved_validation_rows": 0, "approved_validation_tokens": 0,
        "candidate_pool_admitted": False, "training_ready": False, "training_started": False}
    status.setdefault("artifacts", {})[BATCH] = {
        "path": f"{relative}/manifest.json", "sha256": sha256(manifest_path)}
    status["artifacts"]["corpus_readiness_audit"]["sha256"] = sha256(readiness_path)
    status["next_action"] = (
        "Review the 20 displayed Missing Semester Chinese validation candidates in "
        f"{relative}/review.md. Only this sample can be approved; its CC BY-NC-SA 4.0 "
        "terms prohibit commercial use, and foundation training remains blocked.")
    save(status_path, status)
    print(json.dumps({"registered": BATCH, "rows": len(rows),
        "tokens": manifest["candidate_validation_tokens_with_eos"],
        "approved_tokens_added": 0, "training_started": False}, ensure_ascii=False))


if __name__ == "__main__":
    main()
