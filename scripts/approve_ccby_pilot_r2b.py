"""Record approval for exactly the 21 displayed r2b sample rows."""
import hashlib
import json
from pathlib import Path
import sys
import sqlite3

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from petlm.pretrain_increment import canonical_hashes
from petlm.wikimedia_prose import fingerprints


DATE = "2026-11-18"
REVIEWER = "user-confirmed-session-2026-11-18"
NOTE = "用户确认本批 21 条 r2b 新来源样本人工审核通过。"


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


def stats(path: Path):
    rows = load(path).get("rows", [])
    passed = [r for r in rows if r.get("human_decision") == "pass"]
    train = [r for r in passed if r.get("split") == "train"]
    validation = [r for r in passed if r.get("split") == "validation"]
    return {
        "reviewed_rows": len(passed), "approved_train_rows": len(train),
        "approved_train_tokens": sum(int(r["tokens_with_eos"]) for r in train),
        "approved_validation_rows": len(validation),
        "approved_validation_tokens": sum(int(r["tokens_with_eos"]) for r in validation),
        "train_ids": {r["id"] for r in train}, "validation_ids": {r["id"] for r in validation},
    }


def main():
    project = Path(sys.argv[1]).resolve()
    cycle = project / "data/petlm/experiments/foundation-chinese-quality-cycle-r1"
    pilot = cycle / "github-ccby-pilot-r2b"
    review_path = pilot / "review.json"
    review = load(review_path)
    rows = review["rows"]
    if len(rows) != 21 or sum(r.get("split") == "train" for r in rows) != 13 or sum(r.get("split") == "validation" for r in rows) != 8:
        raise RuntimeError("Unexpected r2b shape; expected 13 train and 8 validation rows")
    if any(r.get("human_decision") not in (None, "") for r in rows):
        raise RuntimeError("Review contains partial decisions; refusing to overwrite")

    base = project / "data/petlm/prepared-chinese-v26r1-strict"
    db = sqlite3.connect((base / "clean-index.sqlite").resolve().as_uri() + "?mode=ro", uri=True)
    try:
        parent_hits = [r["id"] for r in rows if db.execute(
            "SELECT 1 FROM hashes WHERE full=? OR prefix=? LIMIT 1", canonical_hashes(r["text"])).fetchone()]
    finally:
        db.close()
    if parent_hits:
        raise RuntimeError(f"Parent full/prefix overlap detected: {len(parent_hits)} rows")

    history_paths = list(cycle.rglob("review.json")) + list(
        (project / "data/petlm/experiments/generation-repair-v1").rglob("review.json"))
    history_paths = [p for p in history_paths if p.resolve() != review_path.resolve()]
    old = set()
    history_rows = 0
    for path in history_paths:
        for prior in load(path).get("rows", []):
            if isinstance(prior, dict) and isinstance(prior.get("text"), str):
                old.update(fingerprints(prior["text"]))
                history_rows += 1
    historical_hits = [r["id"] for r in rows if fingerprints(r["text"]) & old]
    if historical_hits:
        raise RuntimeError(f"Historical review text overlap detected: {len(historical_hits)} rows")
    intra = set()
    for row in rows:
        fp = fingerprints(row["text"])
        if intra & fp:
            raise RuntimeError("Duplicate text fingerprints within r2b sample")
        intra.update(fp)

    for row in rows:
        row.update(human_review_status="approved_sample", human_decision="pass", reviewer=REVIEWER,
                   review_notes=NOTE, training_eligible=row["split"] == "train")
    review["status"] = "human_review_approved_sample_only"
    review["approval"] = {
        "date": DATE, "reviewer_record": REVIEWER, "decision": "pass", "note": NOTE,
        "scope": "these exact 21 displayed r2b rows only; unsampled candidates remain unreviewed",
        "parent_full_prefix_overlap_count": 0, "historical_review_fingerprint_overlap_count": 0,
        "historical_review_files_checked": len(history_paths), "historical_review_rows_checked": history_rows,
    }
    save(review_path, review)

    markdown_path = pilot / "review.md"
    markdown = markdown_path.read_text(encoding="utf-8")
    if markdown.count("人工结论：待审核") != 21:
        raise RuntimeError("Expected 21 pending decisions in review.md")
    markdown = markdown.replace("人工结论：待审核", "人工结论：通过")
    markdown = markdown.replace("审核人：\n", f"审核人：{REVIEWER}\n")
    markdown = markdown.replace("理由：\n", f"理由：{NOTE}\n")
    markdown = markdown.replace("# 新发布者中文 CC BY 4.0 材料审核批次 r2b",
                                "# 新发布者中文 CC BY 4.0 材料审核批次 r2b（抽样审核通过）", 1)
    markdown_path.write_text(markdown, encoding="utf-8")

    manifest_path = pilot / "manifest.json"
    manifest = load(manifest_path)
    train = [r for r in rows if r["split"] == "train"]
    validation = [r for r in rows if r["split"] == "validation"]
    manifest.update({
        "status": "sample_review_approved_unreviewed_candidates_excluded",
        "human_review_completed": True, "human_review_date": DATE, "human_reviewed_rows": len(rows),
        "sample_decision": "pass", "approved_sample_train_rows": len(train),
        "approved_sample_train_tokens": sum(int(r["tokens_with_eos"]) for r in train),
        "approved_sample_validation_rows": len(validation),
        "approved_sample_validation_tokens": sum(int(r["tokens_with_eos"]) for r in validation),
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
        ("github-ccby-pilot-r2b", "github_ccby_r2b"),
    ]
    totals, train_ids, val_ids = {}, {}, {}
    for directory, key in approved_pilots:
        current = stats(cycle / directory / "review.json")
        totals[key] = {name: current[name] for name in (
            "reviewed_rows", "approved_train_rows", "approved_train_tokens",
            "approved_validation_rows", "approved_validation_tokens")}
        totals[key]["scope"] = "individually passed review rows only; unreviewed candidates excluded"
        for record_id in current["train_ids"]:
            train_ids.setdefault(record_id, directory)
        for record_id in current["validation_ids"]:
            val_ids.setdefault(record_id, directory)

    train_tokens = validation_tokens = 0
    for directory, _ in approved_pilots:
        for row in load(cycle / directory / "review.json").get("rows", []):
            if row.get("human_decision") != "pass":
                continue
            if row.get("split") == "train" and train_ids.get(row["id"]) == directory:
                train_tokens += int(row["tokens_with_eos"])
            if row.get("split") == "validation" and val_ids.get(row["id"]) == directory:
                validation_tokens += int(row["tokens_with_eos"])

    readiness_path = cycle / "corpus-readiness-r1.json"
    readiness = load(readiness_path)
    readiness["updated_date"] = DATE
    readiness["sample_reviewed_pilots"] = totals
    readiness.setdefault("pending_candidate_pilots", {}).pop("github_ccby_pilot_r2b", None)
    base_train = int(readiness["current_snapshot"]["training_tokens"])
    readiness["approved_candidate_pilots"] = {
        "reviewed_rows": sum(v["reviewed_rows"] for v in totals.values()),
        "approved_unique_train_rows": len(train_ids), "approved_unique_train_tokens": train_tokens,
        "approved_unique_validation_rows": len(val_ids), "approved_unique_validation_tokens": validation_tokens,
        "combined_train_tokens_including_current_snapshot": base_train + train_tokens,
        "remaining_unique_train_tokens_to_minimum": 2_000_000_000 - base_train - train_tokens,
        "scope": "only individually passed review rows; no unreviewed pilot candidate counts toward admission",
    }
    readiness["decision"] = (
        "No foundation training. r2b 21-row sample passed, but only individually approved rows count; "
        "the 2B unique train-token, 1M independent-validation-token, source diversity and corpus balance gates remain unmet."
    )
    readiness["training_ready"] = False
    save(readiness_path, readiness)

    status_path = cycle / "cycle-status-r1.json"
    status = load(status_path)
    status["updated_date"] = DATE
    status["status"] = "new_pilot_sample_approved_corpus_not_ready"
    status["foundation_training_allowed"] = False
    status["sft_allowed"] = False
    status.setdefault("candidate_pilots", {}).pop("github_ccby_pilot_r2b", None)
    status["candidate_pilots"]["github_ccby_pilot_r2b"] = {
        "path": "data/petlm/experiments/foundation-chinese-quality-cycle-r1/github-ccby-pilot-r2b/manifest.json",
        "review_path": "data/petlm/experiments/foundation-chinese-quality-cycle-r1/github-ccby-pilot-r2b/review.md",
        "status": manifest["status"], "training_source_groups": ["Powfu-zwx/BreakRL"],
        "independent_validation_source_groups": ["IntroToProgramming/IntroductionToProgramming"],
        "reviewed_rows": len(rows), "approved_train_rows": len(train),
        "approved_train_tokens": manifest["approved_sample_train_tokens"],
        "approved_validation_rows": len(validation),
        "approved_validation_tokens": manifest["approved_sample_validation_tokens"],
        "candidate_pool_admitted": False, "training_ready": False, "training_started": False,
    }
    status.setdefault("artifacts", {})["github_ccby_pilot_r2b"] = {
        "path": "data/petlm/experiments/foundation-chinese-quality-cycle-r1/github-ccby-pilot-r2b/manifest.json",
        "sha256": digest(manifest_path),
    }
    status["artifacts"]["corpus_readiness_audit"]["sha256"] = digest(readiness_path)
    status["next_action"] = (
        "The r2b sample passed. Continue adding verified license-compatible sources and expand independent validation; "
        "count only individually approved rows. Training remains blocked by corpus gates."
    )
    save(status_path, status)
    print(json.dumps({
        "r2b_approved_train_rows": len(train), "r2b_approved_train_tokens": manifest["approved_sample_train_tokens"],
        "r2b_approved_validation_rows": len(validation),
        "r2b_approved_validation_tokens": manifest["approved_sample_validation_tokens"],
        "cumulative_approved_train_tokens": train_tokens,
        "cumulative_approved_validation_tokens": validation_tokens,
        "combined_with_parent": base_train + train_tokens,
        "training_ready": False, "training_started": False,
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
