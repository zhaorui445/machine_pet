"""Record approval of exactly the displayed OpenHarmony validation sample."""
from datetime import date
import json
from pathlib import Path
import sqlite3
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from petlm.pretrain_increment import canonical_hashes
from petlm.run import checksum
from petlm.wikimedia_prose import fingerprints


DATE = date.today().isoformat()
REVIEWER = f"user-confirmed-session-{DATE}"
NOTE = "用户确认本批 2 条 OpenHarmony 中文文档独立验证样本人工审核通过。"


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path: Path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    root = Path(sys.argv[1]).resolve()
    cycle = root / "data/petlm/experiments/foundation-chinese-quality-cycle-r1"
    pilot = cycle / "openharmony-docs-validation-r1d"
    review_path = pilot / "review.json"
    review = load(review_path)
    rows = review.get("rows", [])
    if review.get("status") != "pending_human_review" or len(rows) != 2:
        raise RuntimeError("Expected exactly two pending OpenHarmony r1d rows")
    if any(row.get("split") != "validation" or row.get("human_decision") not in (None, "") for row in rows):
        raise RuntimeError("Unexpected split or partial review decision")
    if any(row.get("training_eligible") for row in rows):
        raise RuntimeError("Validation rows must remain ineligible for training")

    base = root / "data/petlm/prepared-chinese-v26r1-strict"
    meta = load(base / "clean-index.meta.json")
    if checksum(base / "manifest.json") != meta["snapshot_manifest_sha256"]:
        raise RuntimeError("Parent corpus manifest integrity check failed")
    db = sqlite3.connect((base / "clean-index.sqlite").resolve().as_uri() + "?mode=ro", uri=True)
    try:
        parent_hits = [row["id"] for row in rows if db.execute(
            "SELECT 1 FROM hashes WHERE full=? OR prefix=? LIMIT 1", canonical_hashes(row["text"])).fetchone()]
    finally:
        db.close()
    if parent_hits:
        raise RuntimeError(f"Parent overlap detected: {len(parent_hits)} rows")

    history_files = [path for path in cycle.rglob("review.json") if path.resolve() != review_path.resolve()]
    old_fingerprints, history_rows = set(), 0
    for path in history_files:
        prior_review = load(path)
        for prior in prior_review.get("rows", []):
            if prior.get("human_decision") in ("pass", "fail", "reject") and prior.get("text"):
                old_fingerprints.update(fingerprints(prior["text"]))
                history_rows += 1
    if any(fingerprints(row["text"]) & old_fingerprints for row in rows):
        raise RuntimeError("Overlap with an already-reviewed sample detected")
    seen = set()
    for row in rows:
        current = fingerprints(row["text"])
        if seen & current:
            raise RuntimeError("Duplicate text inside OpenHarmony r1d sample")
        seen.update(current)

    for row in rows:
        row.update(human_review_status="approved_sample", human_decision="pass",
                   reviewer=REVIEWER, review_notes=NOTE, training_eligible=False)
    review["status"] = "human_review_approved_sample_only"
    review["approval"] = {
        "date": DATE, "reviewer_record": REVIEWER, "decision": "pass", "note": NOTE,
        "scope": "these exact two displayed validation rows only; unsampled candidates remain unreviewed",
        "parent_full_prefix_overlap_count": 0,
        "historical_review_fingerprint_overlap_count": 0,
        "historical_review_files_checked": len(history_files),
        "historical_review_rows_checked": history_rows,
    }
    save(review_path, review)

    review_md_path = pilot / "review.md"
    markdown = review_md_path.read_text(encoding="utf-8")
    if markdown.count("人工结论：待审核") != len(rows):
        raise RuntimeError("Markdown sample count does not match JSON")
    markdown = markdown.replace("人工结论：待审核", "人工结论：通过")
    markdown = markdown.replace("审核人：\n", f"审核人：{REVIEWER}\n")
    markdown = markdown.replace("理由：\n", f"理由：{NOTE}\n")
    markdown = markdown.replace("# OpenHarmony 中文文档独立验证候选审核批次 r1d",
                                "# OpenHarmony 中文文档独立验证候选审核批次 r1d（抽样审核通过）", 1)
    review_md_path.write_text(markdown, encoding="utf-8")

    approved_tokens = sum(int(row["tokens_with_eos"]) for row in rows)
    manifest_path = pilot / "manifest.json"
    manifest = load(manifest_path)
    manifest.update({"status": "sample_review_approved_unreviewed_candidates_excluded",
        "human_review_completed": True, "human_review_date": DATE,
        "human_reviewed_rows": len(rows), "sample_decision": "pass",
        "approved_sample_validation_rows": len(rows),
        "approved_sample_validation_tokens": approved_tokens,
        "candidate_pool_admitted": False, "unreviewed_candidate_rows_admitted": 0,
        "training_ready": False, "training_started": False,
        "approval": {"date": DATE, "reviewer_record": REVIEWER, "decision": "pass", "note": NOTE,
                     "parent_full_prefix_overlap_count": 0,
                     "historical_review_fingerprint_overlap_count": 0}})
    manifest.setdefault("files", {})["review.json"] = checksum(review_path)
    manifest["files"]["review.md"] = checksum(review_md_path)
    save(manifest_path, manifest)

    readiness_path = cycle / "corpus-readiness-r1.json"
    readiness = load(readiness_path)
    readiness["updated_date"] = DATE
    pilots = readiness.setdefault("sample_reviewed_pilots", {})
    pilots["openharmony_docs_validation_r1d"] = {
        "reviewed_rows": len(rows), "approved_train_rows": 0, "approved_train_tokens": 0,
        "approved_validation_rows": len(rows), "approved_validation_tokens": approved_tokens,
        "scope": "individually passed validation rows only; source remains validation-only",
    }
    totals = [item for item in pilots.values() if isinstance(item, dict) and "reviewed_rows" in item]
    train_rows = sum(item["approved_train_rows"] for item in totals)
    train_tokens = sum(item["approved_train_tokens"] for item in totals)
    validation_rows = sum(item["approved_validation_rows"] for item in totals)
    validation_tokens = sum(item["approved_validation_tokens"] for item in totals)
    base_train = int(readiness["current_snapshot"]["training_tokens"])
    readiness["approved_candidate_pilots"] = {
        "reviewed_rows": sum(item["reviewed_rows"] for item in totals),
        "approved_unique_train_rows": train_rows, "approved_unique_train_tokens": train_tokens,
        "approved_unique_validation_rows": validation_rows,
        "approved_unique_validation_tokens": validation_tokens,
        "combined_train_tokens_including_current_snapshot": base_train + train_tokens,
        "remaining_unique_train_tokens_to_minimum": 2_000_000_000 - base_train - train_tokens,
        "scope": "only individually passed review rows; no unreviewed pilot candidate counts toward admission",
    }
    readiness.setdefault("pending_candidate_pilots", {}).pop("openharmony_docs_validation_r1d", None)
    readiness["decision"] = (
        "No foundation training. The OpenHarmony Chinese documentation sample passed as validation-only material; "
        "the 1M independent-validation-token, 2B unique training-token, source diversity and corpus balance gates remain unmet."
    )
    readiness["training_ready"] = False
    save(readiness_path, readiness)

    status_path = cycle / "cycle-status-r1.json"
    status = load(status_path)
    status["updated_date"] = DATE
    status["status"] = "new_validation_sample_approved_corpus_not_ready"
    status["foundation_training_allowed"] = False
    status["sft_allowed"] = False
    status.setdefault("candidate_pilots", {})["openharmony_docs_validation_r1d"] = {
        "path": "data/petlm/experiments/foundation-chinese-quality-cycle-r1/openharmony-docs-validation-r1d/manifest.json",
        "review_path": "data/petlm/experiments/foundation-chinese-quality-cycle-r1/openharmony-docs-validation-r1d/review.md",
        "status": manifest["status"], "training_source_groups": [],
        "independent_validation_source_groups": ["openharmony/docs"],
        "reviewed_rows": len(rows), "approved_train_rows": 0, "approved_train_tokens": 0,
        "approved_validation_rows": len(rows), "approved_validation_tokens": approved_tokens,
        "candidate_pool_admitted": False, "training_ready": False, "training_started": False,
    }
    status.setdefault("artifacts", {})["openharmony_docs_validation_r1d"] = {
        "path": "data/petlm/experiments/foundation-chinese-quality-cycle-r1/openharmony-docs-validation-r1d/manifest.json",
        "sha256": checksum(manifest_path),
    }
    status["artifacts"]["corpus_readiness_audit"]["sha256"] = checksum(readiness_path)
    status["next_action"] = (
        "The OpenHarmony Chinese documentation validation sample passed. Continue adding source-disjoint licensed validation material; "
        "foundation training remains blocked until corpus admission thresholds pass."
    )
    save(status_path, status)
    print(json.dumps({"approved_validation_rows": len(rows),
        "approved_validation_tokens": approved_tokens,
        "approved_unique_train_tokens": train_tokens,
        "approved_unique_validation_tokens": validation_tokens,
        "training_ready": False, "training_started": False}, ensure_ascii=False))


if __name__ == "__main__":
    main()
