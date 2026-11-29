"""Record user approval for only the 36 displayed CC BY 4.0 sample rows."""
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from petlm.pretrain_increment import canonical_hashes
from petlm.wikimedia_prose import fingerprints


DATE = "2026-11-17"
REVIEWER = "user-confirmed-session-2026-11-17"
NOTE = "用户确认本批 36 条 CC BY 4.0 新来源样本人工审查通过。"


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


def sample_stats(path: Path):
    rows = load(path).get("rows", [])
    passed = [row for row in rows if row.get("human_decision") == "pass"]
    train = [row for row in passed if row.get("split") == "train"]
    validation = [row for row in passed if row.get("split") == "validation"]
    return {
        "reviewed_rows": len(passed), "approved_train_rows": len(train),
        "approved_train_tokens": sum(int(row["tokens_with_eos"]) for row in train),
        "approved_validation_rows": len(validation),
        "approved_validation_tokens": sum(int(row["tokens_with_eos"]) for row in validation),
        "train_ids": {row["id"] for row in train}, "validation_ids": {row["id"] for row in validation},
    }


def main():
    project = Path(sys.argv[1]).resolve()
    cycle = project / "data/petlm/experiments/foundation-chinese-quality-cycle-r1"
    pilot = cycle / "github-ccby-pilot-r1"
    review_path = pilot / "review.json"
    review = load(review_path)
    rows = review["rows"]
    if len(rows) != 36 or sum(row.get("split") == "train" for row in rows) != 12 or sum(row.get("split") == "validation" for row in rows) != 24:
        raise RuntimeError("Unexpected sample shape; expected 12 train and 24 validation rows")
    if any(row.get("human_decision") not in (None, "") for row in rows):
        raise RuntimeError("Review contains partial decisions; refusing to overwrite")

    # Confirm exact/prefix absence from the fixed parent and prior displayed reviews.
    base = project / "data/petlm/prepared-chinese-v26r1-strict"
    db = sqlite3.connect((base / "clean-index.sqlite").resolve().as_uri() + "?mode=ro", uri=True)
    try:
        parent_hits = [row["id"] for row in rows if db.execute(
            "SELECT 1 FROM hashes WHERE full=? OR prefix=? LIMIT 1", canonical_hashes(row["text"])).fetchone()]
    finally:
        db.close()
    if parent_hits:
        raise RuntimeError(f"Parent overlap found for {len(parent_hits)} sample rows")

    prior_paths = list((cycle).rglob("review.json")) + list(
        (project / "data/petlm/experiments/generation-repair-v1").rglob("review.json"))
    prior_paths = [path for path in prior_paths if path.resolve() != review_path.resolve()]
    prior_fingerprints = set()
    prior_rows = 0
    for path in prior_paths:
        obj = load(path)
        for prior in obj.get("rows", []):
            if isinstance(prior, dict) and isinstance(prior.get("text"), str):
                prior_fingerprints.update(fingerprints(prior["text"]))
                prior_rows += 1
    overlaps = [row["id"] for row in rows if fingerprints(row["text"]) & prior_fingerprints]
    if overlaps:
        raise RuntimeError(f"Historical review overlap found for {len(overlaps)} sample rows")
    intra = set()
    for row in rows:
        fp = fingerprints(row["text"])
        if intra & fp:
            raise RuntimeError("Duplicate text fingerprints inside the sample")
        intra.update(fp)

    for row in rows:
        row.update(human_review_status="approved_sample", human_decision="pass", reviewer=REVIEWER,
                   review_notes=NOTE, training_eligible=row["split"] == "train")
    review["status"] = "human_review_approved_sample_only"
    review["approval"] = {
        "date": DATE, "reviewer_record": REVIEWER, "decision": "pass", "note": NOTE,
        "scope": "the exact 36 displayed rows only; unsampled candidates remain unreviewed",
        "parent_full_prefix_overlap_count": 0,
        "historical_review_fingerprint_overlap_count": 0,
        "historical_review_files_checked": len(prior_paths),
        "historical_review_rows_checked": prior_rows,
    }
    save(review_path, review)

    markdown_path = pilot / "review.md"
    markdown = markdown_path.read_text(encoding="utf-8")
    if markdown.count("人工结论：待审核") != 36:
        raise RuntimeError("Review markdown decision count is not 36")
    markdown = markdown.replace("人工结论：待审核", "人工结论：通过")
    markdown = markdown.replace("审核人：\n", f"审核人：{REVIEWER}\n")
    markdown = markdown.replace("理由：\n", f"理由：{NOTE}\n")
    markdown = markdown.replace("# 新发布者 CC BY 4.0 中文材料审核批次 r1",
                                "# 新发布者 CC BY 4.0 中文材料审核批次 r1（抽样审查通过）", 1)
    markdown_path.write_text(markdown, encoding="utf-8")

    manifest_path = pilot / "manifest.json"
    manifest = load(manifest_path)
    train = [row for row in rows if row["split"] == "train"]
    validation = [row for row in rows if row["split"] == "validation"]
    manifest.update({
        "status": "sample_review_approved_unreviewed_candidates_excluded",
        "human_review_completed": True, "human_review_date": DATE, "human_reviewed_rows": len(rows),
        "sample_decision": "pass", "approved_sample_train_rows": len(train),
        "approved_sample_train_tokens": sum(int(row["tokens_with_eos"]) for row in train),
        "approved_sample_validation_rows": len(validation),
        "approved_sample_validation_tokens": sum(int(row["tokens_with_eos"]) for row in validation),
        "candidate_pool_admitted": False, "unreviewed_candidate_rows_admitted": 0,
        "training_ready": False, "training_started": False,
        "approval": {"date": DATE, "reviewer_record": REVIEWER, "decision": "pass", "note": NOTE,
                     "parent_full_prefix_overlap_count": 0, "historical_review_fingerprint_overlap_count": 0},
    })
    manifest.setdefault("files", {})["review.json"] = digest(review_path)
    manifest["files"]["review.md"] = digest(markdown_path)
    save(manifest_path, manifest)

    approved_pilots = [
        ("wikimedia-pilot-r1", "wikimedia"),
        ("licensed-prose-pilot-r1", "licensed_prose"),
        ("wikimedia-pilot-r2c", "wikimedia_r2c"),
        ("wikimedia-pilot-r2e", "wikimedia_r2e"),
        ("wikimedia-pilot-r2f", "wikimedia_r2f"),
        ("github-ccby-pilot-r1", "github_ccby_r1"),
    ]
    totals, train_ids, validation_ids = {}, {}, {}
    for directory, key in approved_pilots:
        stats = sample_stats(cycle / directory / "review.json")
        totals[key] = {field: stats[field] for field in (
            "reviewed_rows", "approved_train_rows", "approved_train_tokens",
            "approved_validation_rows", "approved_validation_tokens")}
        totals[key]["scope"] = "individually passed review rows only; unreviewed candidates excluded"
        for item in stats["train_ids"]:
            train_ids.setdefault(item, directory)
        for item in stats["validation_ids"]:
            validation_ids.setdefault(item, directory)

    approved_train_tokens = approved_validation_tokens = 0
    for directory, _ in approved_pilots:
        for row in load(cycle / directory / "review.json").get("rows", []):
            if row.get("human_decision") != "pass":
                continue
            if row.get("split") == "train" and train_ids.get(row["id"]) == directory:
                approved_train_tokens += int(row["tokens_with_eos"])
            if row.get("split") == "validation" and validation_ids.get(row["id"]) == directory:
                approved_validation_tokens += int(row["tokens_with_eos"])

    readiness_path = cycle / "corpus-readiness-r1.json"
    readiness = load(readiness_path)
    base_train = int(readiness["current_snapshot"]["training_tokens"])
    readiness["updated_date"] = DATE
    readiness["sample_reviewed_pilots"] = totals
    readiness["pending_candidate_pilots"].pop("github_ccby_pilot_r1", None)
    readiness["approved_candidate_pilots"] = {
        "reviewed_rows": sum(item["reviewed_rows"] for item in totals.values()),
        "approved_unique_train_rows": len(train_ids), "approved_unique_train_tokens": approved_train_tokens,
        "approved_unique_validation_rows": len(validation_ids),
        "approved_unique_validation_tokens": approved_validation_tokens,
        "combined_train_tokens_including_current_snapshot": base_train + approved_train_tokens,
        "remaining_unique_train_tokens_to_minimum": 2_000_000_000 - base_train - approved_train_tokens,
        "scope": "only individually passed review rows; no unreviewed pilot candidate counts toward admission",
    }
    readiness["decision"] = (
        "No foundation training. The new 36-row CC BY 4.0 sample passed, but only individually approved sample rows "
        "count; source diversity, 2B unique training-token and 1M independent-validation-token admission gates remain unmet."
    )
    readiness["training_ready"] = False
    save(readiness_path, readiness)

    status_path = cycle / "cycle-status-r1.json"
    status = load(status_path)
    status["updated_date"] = DATE
    status["status"] = "new_pilot_sample_approved_corpus_not_ready"
    status["foundation_training_allowed"] = False
    status["sft_allowed"] = False
    status["candidate_pilots"].pop("github_ccby_pilot_r1", None)
    status["candidate_pilots"]["github_ccby_pilot_r1"] = {
        "path": "data/petlm/experiments/foundation-chinese-quality-cycle-r1/github-ccby-pilot-r1/manifest.json",
        "review_path": "data/petlm/experiments/foundation-chinese-quality-cycle-r1/github-ccby-pilot-r1/review.md",
        "status": manifest["status"], "training_source_groups": ["wenweili/AlJabr-1"],
        "independent_validation_source_groups": ["xagr/GRAVITY", "bfenetworks/bfe-book"],
        "reviewed_rows": len(rows), "approved_train_rows": len(train),
        "approved_train_tokens": manifest["approved_sample_train_tokens"],
        "approved_validation_rows": len(validation),
        "approved_validation_tokens": manifest["approved_sample_validation_tokens"],
        "candidate_pool_admitted": False, "training_ready": False, "training_started": False,
    }
    status.setdefault("artifacts", {})["github_ccby_pilot_r1"] = {
        "path": "data/petlm/experiments/foundation-chinese-quality-cycle-r1/github-ccby-pilot-r1/manifest.json",
        "sha256": digest(manifest_path),
    }
    status["artifacts"]["corpus_readiness_audit"]["sha256"] = digest(readiness_path)
    status["next_action"] = (
        "The new CC BY 4.0 sample passed. Continue identifying clearly licensed publishers and build larger, "
        "source-diverse independent validation; only individually approved rows count and all corpus gates still block training."
    )
    save(status_path, status)
    print(json.dumps({
        "approved_train_rows": len(train), "approved_train_tokens": manifest["approved_sample_train_tokens"],
        "approved_validation_rows": len(validation), "approved_validation_tokens": manifest["approved_sample_validation_tokens"],
        "cumulative_approved_train_tokens": approved_train_tokens,
        "cumulative_approved_validation_tokens": approved_validation_tokens,
        "combined_with_current_snapshot": base_train + approved_train_tokens,
        "parent_overlap": len(parent_hits), "historical_review_overlap": len(overlaps),
        "training_ready": False, "training_started": False,
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
