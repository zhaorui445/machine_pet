"""Register the new CC BY r3 sample as pending, after current dedup checks."""
import hashlib
import json
from pathlib import Path
import sys
import sqlite3

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from petlm.pretrain_increment import canonical_hashes
from petlm.wikimedia_prose import fingerprints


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
    pilot = cycle / "github-ccby-pilot-r3"
    review_path = pilot / "review.json"
    review = load(review_path)
    rows = review["rows"]
    if not rows or any(row.get("human_decision") for row in rows):
        raise RuntimeError("Expected a non-empty, fully pending review sample")

    base = project / "data/petlm/prepared-chinese-v26r1-strict"
    db = sqlite3.connect((base / "clean-index.sqlite").resolve().as_uri() + "?mode=ro", uri=True)
    try:
        parent_hits = [row["id"] for row in rows if db.execute(
            "SELECT 1 FROM hashes WHERE full=? OR prefix=? LIMIT 1", canonical_hashes(row["text"])).fetchone()]
    finally:
        db.close()
    if parent_hits:
        raise RuntimeError(f"Parent overlap appeared: {len(parent_hits)}")

    history_paths = list(cycle.rglob("review.json")) + list(
        (project / "data/petlm/experiments/generation-repair-v1").rglob("review.json"))
    history_paths = [path for path in history_paths if path.resolve() != review_path.resolve()]
    old = set()
    old_rows = 0
    for path in history_paths:
        for prior in load(path).get("rows", []):
            if isinstance(prior, dict) and isinstance(prior.get("text"), str):
                old.update(fingerprints(prior["text"]))
                old_rows += 1
    history_hits = [row["id"] for row in rows if fingerprints(row["text"]) & old]
    if history_hits:
        raise RuntimeError(f"Historical review overlap appeared: {len(history_hits)}")

    audit = {"status": "complete_no_matches", "historical_review_files_checked": len(history_paths),
             "historical_review_rows_checked": old_rows, "historical_fingerprint_overlap_rows": 0,
             "parent_full_prefix_overlap_rows": 0}
    review["historical_review_fingerprint_audit"] = audit
    save(review_path, review)
    audit_path = pilot / "history-dedup-audit.json"
    save(audit_path, audit)
    review_md = pilot / "review.md"
    md = review_md.read_text(encoding="utf-8")
    md = md.replace("已对父模型 train/validation/test 索引做全文和前缀排重，并将与历史审核文本重叠的内容在展示前排除。逐条审核语法、自然度、事实、隐私与署名。",
        f"已对父模型索引及 {len(history_paths)} 份历史审核记录中的 {old_rows:,} 条文本做全文/前缀/段落/长句指纹排重，当前样本重叠为 0。逐条审核语法、自然度、事实、隐私与署名。")
    review_md.write_text(md, encoding="utf-8")

    manifest_path = pilot / "manifest.json"
    manifest = load(manifest_path)
    manifest["historical_review_fingerprint_audit"] = audit
    manifest["prior_historical_review_sample_overlap_count"] = 0
    manifest["files"] = {"review.json": digest(review_path), "review.md": digest(review_md),
                          "history-dedup-audit.json": digest(audit_path)}
    save(manifest_path, manifest)

    pending_tokens = sum(int(row["tokens_with_eos"]) for row in rows)
    item = {
        "path": "data/petlm/experiments/foundation-chinese-quality-cycle-r1/github-ccby-pilot-r3/manifest.json",
        "review_path": "data/petlm/experiments/foundation-chinese-quality-cycle-r1/github-ccby-pilot-r3/review.md",
        "status": "pending_human_review_not_admitted", "source_roles_fixed": True,
        "training_source_groups": [], "validation_source_groups": ["ansonli-dev/ai-native-sdlc-blueprint"],
        "candidate_train_rows": 0, "candidate_train_tokens": 0,
        "candidate_validation_rows": len(rows), "candidate_validation_tokens": pending_tokens,
        "historical_review_files_checked": len(history_paths), "historical_review_rows_checked": old_rows,
        "candidate_pool_admitted": False, "approved_rows": 0,
        "training_ready": False, "training_started": False,
    }
    readiness_path = cycle / "corpus-readiness-r1.json"
    readiness = load(readiness_path)
    readiness.setdefault("pending_candidate_pilots", {})["github_ccby_pilot_r3"] = item
    readiness["updated_date"] = "2026-11-18"
    readiness["training_ready"] = False
    save(readiness_path, readiness)
    status_path = cycle / "cycle-status-r1.json"
    status = load(status_path)
    status.setdefault("candidate_pilots", {})["github_ccby_pilot_r3"] = item
    status["foundation_training_allowed"] = False
    status["sft_allowed"] = False
    status.setdefault("artifacts", {})["github_ccby_pilot_r3"] = {
        "path": "data/petlm/experiments/foundation-chinese-quality-cycle-r1/github-ccby-pilot-r3/manifest.json",
        "sha256": digest(manifest_path),
    }
    status["artifacts"]["corpus_readiness_audit"]["sha256"] = digest(readiness_path)
    status["next_action"] = (
        "Review the seven new validation-only CC BY 4.0 course-text rows. They remain pending and do not count yet. "
        "Continue finding additional clearly licensed publishers and expanding independent validation; training remains blocked."
    )
    save(status_path, status)
    print(json.dumps({"pending_validation_rows": len(rows), "pending_validation_tokens": pending_tokens,
        "historical_review_files_checked": len(history_paths), "historical_review_rows_checked": old_rows,
        "historical_overlap": 0, "parent_overlap": 0, "training_ready": False,
        "training_started": False}, ensure_ascii=False))


if __name__ == "__main__":
    main()
