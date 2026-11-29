import hashlib
import json
from pathlib import Path
import sys


DATE = "2026-11-17"
REVIEWER = "user-confirmed-session-2026-11-17"
NOTE = "用户确认本批抽样人工审核通过。"


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    project = Path(sys.argv[1]).resolve()
    cycle = project / "data/petlm/experiments/foundation-chinese-quality-cycle-r1"
    batch = cycle / "wikimedia-pilot-r2c"
    review_path = batch / "review.json"
    review = load(review_path)
    rows = review["rows"]
    if len(rows) != 70:
        raise RuntimeError(f"Expected the reviewed 70-row sample, found {len(rows)}")
    if review.get("approval", {}).get("decision") == "pass":
        print("Review already recorded as passed")
        return
    if any(row.get("human_decision") not in (None, "") for row in rows):
        raise RuntimeError("Review contains partial decisions; refusing to overwrite them")

    review["status"] = "human_review_approved"
    review["approval"] = {
        "date": DATE,
        "reviewer_record": REVIEWER,
        "decision": "pass",
        "note": NOTE,
        "scope": "70 stratified samples only; unreviewed candidate records are not individually approved",
    }
    for row in rows:
        row["human_review_status"] = "approved_sample"
        row["human_decision"] = "pass"
        row["reviewer"] = REVIEWER
        row["review_notes"] = NOTE
        row["training_eligible"] = False
    save(review_path, review)

    markdown = batch / "review.md"
    text = markdown.read_text(encoding="utf-8")
    if text.count("人工结论：待审核") != len(rows):
        raise RuntimeError("Review markdown pending count does not match review.json")
    text = text.replace("人工结论：待审核", "人工结论：通过")
    text = text.replace("审核人：\n", f"审核人：{REVIEWER}\n")
    text = text.replace("理由：\n", f"理由：{NOTE}\n")
    text = text.replace("# 新来源中文正文与独立验证：人工抽样复核", "# 新来源中文正文与独立验证：人工抽样复核（已通过）", 1)
    markdown.write_text(text, encoding="utf-8")

    manifest_path = batch / "manifest.json"
    manifest = load(manifest_path)
    manifest["status"] = "sample_review_approved_candidate_pool_admitted_not_corpus_ready"
    manifest["human_review_completed"] = True
    manifest["human_review_date"] = DATE
    manifest["human_reviewed_rows"] = len(rows)
    manifest["sample_decision"] = "pass"
    manifest["sample_approval_scope"] = "sample approval only; unreviewed records are not individually approved"
    manifest["candidate_pool_admitted"] = True
    manifest["training_ready"] = False
    manifest["training_started"] = False
    manifest["approval"] = {"date": DATE, "reviewer_record": REVIEWER, "decision": "pass", "note": NOTE}
    manifest.setdefault("files", {})["review.json"] = digest(review_path)
    manifest["files"]["review.md"] = digest(markdown)
    save(manifest_path, manifest)

    status_path = cycle / "cycle-status-r1.json"
    status = load(status_path)
    status["updated_date"] = DATE
    status["status"] = "pilot_samples_approved_corpus_not_ready"
    status["foundation_training_allowed"] = False
    status["sft_allowed"] = False
    pilot = status["candidate_pilots"]["wikimedia_r2"]
    pilot.update({
        "status": "sample_review_approved_candidate_pool_admitted_not_corpus_ready",
        "human_review_status": "approved",
        "human_review_date": DATE,
        "reviewed_rows": len(rows),
        "sample_decision": "pass",
        "candidate_pool_admitted": True,
        "training_ready": False,
        "training_started": False,
    })
    status["artifacts"]["wikimedia_r2"]["sha256"] = digest(manifest_path)
    status["next_action"] = (
        "Continue acquiring and screening licensed, source-diverse Chinese text and independent validation. "
        "Only the 70-row sample was individually reviewed; unreviewed records remain unapproved. "
        "Do not train until the full corpus admission thresholds pass."
    )

    readiness_path = cycle / "corpus-readiness-r1.json"
    readiness = load(readiness_path)
    pending = readiness.setdefault("pending_candidate_pilots", {}).pop("wikimedia_r2", {})
    approved = readiness.setdefault("approved_candidate_pilots", {})
    approved["wikimedia_r2"] = {
        **pending,
        "human_review_status": "sample_approved",
        "reviewed_rows": len(rows),
        "sample_decision": "pass",
        "candidate_pool_admitted": True,
        "approved_train_tokens": manifest["tokens_with_eos"].get("zhwikiversity/train", 0),
        "approved_independent_validation_tokens": manifest["tokens_with_eos"].get("zhwikinews/validation", 0),
        "unreviewed_records_individually_approved": False,
    }
    existing_approved = 288_774
    base_train = readiness["current_snapshot"]["training_tokens"]
    new_approved = manifest["tokens_with_eos"].get("zhwikiversity/train", 0)
    total_approved_candidates = existing_approved + new_approved
    combined = base_train + total_approved_candidates
    readiness["updated_date"] = DATE
    readiness["approved_candidate_totals"] = {
        "previously_approved_candidate_train_tokens": existing_approved,
        "wikimedia_r2_sample_approved_pool_train_tokens": new_approved,
        "combined_train_tokens_including_current_snapshot": combined,
        "remaining_unique_train_tokens_to_2b_minimum": 2_000_000_000 - combined,
        "new_source_disjoint_validation_tokens": manifest["tokens_with_eos"].get("zhwikinews/validation", 0),
        "scope": "approved candidate pools are not yet merged into a frozen training snapshot",
    }
    readiness["decision"] = (
        "No foundation training. The new 70-row source-stratified sample passed, but the pilot remains small, "
        "unreviewed records are not individually approved, source balance is incomplete, and the corpus remains "
        "below the 2B unique-token minimum and 1M independent-validation-token target."
    )
    readiness["training_ready"] = False
    save(readiness_path, readiness)
    status["artifacts"]["corpus_readiness_audit"]["sha256"] = digest(readiness_path)
    save(status_path, status)
    print(json.dumps({
        "reviewed_rows_passed": len(rows),
        "train_candidate_tokens_admitted": new_approved,
        "independent_validation_tokens": manifest["tokens_with_eos"].get("zhwikinews/validation", 0),
        "combined_train_tokens": combined,
        "remaining_to_2b": 2_000_000_000 - combined,
        "training_ready": False,
        "training_started": False,
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
