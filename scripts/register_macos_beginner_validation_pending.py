"""Register the Mac beginner guide sample as pending validation review."""
from datetime import date
import hashlib
import json
from pathlib import Path
import sys

BATCH = "macos-beginner-validation-r1"
SOURCE = "1em0ntea/macos-for-beginners"


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path: Path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def digest(path: Path):
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def main():
    root = Path(sys.argv[1]).resolve()
    cycle = root / "data/petlm/experiments/foundation-chinese-quality-cycle-r1"
    pilot = cycle / BATCH
    manifest_path = pilot / "manifest.json"
    manifest = load(manifest_path)
    review = load(pilot / "review.json")
    rows = review.get("rows", [])
    audit = manifest.get("history_dedup_audit", {})
    if manifest.get("status") != "pending_human_review" or len(rows) != 14:
        raise RuntimeError("Expected a 14-row Mac guide batch pending review")
    if any(row.get("human_decision") or row.get("training_eligible") or row.get("split") != "validation" for row in rows):
        raise RuntimeError("Mac guide validation-only review invariants failed")
    if audit.get("parent_full_prefix_overlap_rows") != 0 or audit.get("historical_fingerprint_overlap_rows") != 0:
        raise RuntimeError("Mac guide duplicate audit is not clean")

    relative = f"data/petlm/experiments/foundation-chinese-quality-cycle-r1/{BATCH}"
    tokens = int(manifest["candidate_validation_tokens_with_eos"])
    readiness_path = cycle / "corpus-readiness-r1.json"
    readiness = load(readiness_path)
    readiness.setdefault("pending_candidate_pilots", {})[BATCH] = {
        "path": f"{relative}/manifest.json", "review_path": f"{relative}/review.md",
        "source": SOURCE, "role": "validation_only", "rows": len(rows),
        "candidate_validation_tokens": tokens, "license": "CC-BY-4.0",
        "status": "pending_human_review", "approved_tokens": 0, "training_started": False}
    readiness["updated_date"] = date.today().isoformat()
    readiness["training_ready"] = False
    save(readiness_path, readiness)

    status_path = cycle / "cycle-status-r1.json"
    status = load(status_path)
    status.update(status="validation_candidate_pending_review_corpus_not_ready",
        updated_date=date.today().isoformat(), foundation_training_allowed=False, sft_allowed=False)
    status.setdefault("candidate_pilots", {})[BATCH] = {
        "path": f"{relative}/manifest.json", "review_path": f"{relative}/review.md",
        "status": "pending_human_review_not_admitted", "training_source_groups": [],
        "independent_validation_source_groups": [SOURCE], "reviewed_rows": 0,
        "candidate_validation_rows": len(rows), "candidate_validation_tokens": tokens,
        "approved_train_rows": 0, "approved_train_tokens": 0,
        "approved_validation_rows": 0, "approved_validation_tokens": 0,
        "candidate_pool_admitted": False, "training_ready": False, "training_started": False}
    status.setdefault("artifacts", {})[BATCH] = {
        "path": f"{relative}/manifest.json", "sha256": digest(manifest_path)}
    status["artifacts"]["corpus_readiness_audit"]["sha256"] = digest(readiness_path)
    status["next_action"] = (
        f"Review the 14 displayed Mac beginner guide validation-only candidates in {relative}/review.md. "
        "Only individually approved rows may count; training and SFT remain blocked.")
    save(status_path, status)
    print(json.dumps({"registered": BATCH, "rows": len(rows), "pending_tokens": tokens,
        "approved_tokens_added": 0, "training_ready": False, "training_started": False}, ensure_ascii=False))


if __name__ == "__main__":
    main()
