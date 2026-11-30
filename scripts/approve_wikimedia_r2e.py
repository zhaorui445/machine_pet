import hashlib
import json
from pathlib import Path
import sys


DATE = "2026-11-17"
REVIEWER = "user-confirmed-session-2026-11-17"
NOTE = "用户确认本批 70 条新样本人工审核通过。"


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


def approved_sample(path: Path) -> dict:
    obj = load(path)
    passed = [row for row in obj["rows"] if row.get("human_decision") == "pass"]
    train = [row for row in passed if row.get("split") == "train"]
    validation = [row for row in passed if row.get("split") == "validation"]
    return {
        "rows": len(passed),
        "train_rows": len(train),
        "train_tokens": sum(int(row["tokens_with_eos"]) for row in train),
        "validation_rows": len(validation),
        "validation_tokens": sum(int(row["tokens_with_eos"]) for row in validation),
        "train_ids": {row["id"] for row in train},
        "validation_ids": {row["id"] for row in validation},
    }


def main() -> None:
    project = Path(sys.argv[1]).resolve()
    cycle = project / "data/petlm/experiments/foundation-chinese-quality-cycle-r1"
    batch = cycle / "wikimedia-pilot-r2e"
    review_path = batch / "review.json"
    review = load(review_path)
    rows = review["rows"]
    if len(rows) != 70 or sum(row.get("split") == "train" for row in rows) != 40 or sum(row.get("split") == "validation" for row in rows) != 30:
        raise RuntimeError("Unexpected r2e sample shape; expected 40 train and 30 validation rows")
    if any(row.get("human_decision") not in (None, "") for row in rows):
        raise RuntimeError("Review has existing partial decisions; refusing to overwrite")
    prior_files = [
        cycle / "wikimedia-pilot-r1/review.json",
        cycle / "licensed-prose-pilot-r1/review.json",
        cycle / "wikimedia-pilot-r2c/review.json",
        cycle / "wikimedia-pilot-r2d/review.json",
    ]
    prior_fingerprints = set()
    import re
    def fingerprints(text: str):
        compact = "".join(text.split())
        parts = [compact, compact[:300]]
        parts.extend("".join(p.split()) for p in text.splitlines() if len("".join(p.split())) >= 80)
        parts.extend("".join(p.split()) for p in re.split(r"[。！？!?\n]+", text) if len("".join(p.split())) >= 40)
        return {hashlib.sha256(p.encode()).hexdigest() for p in parts}
    for path in prior_files:
        for row in load(path).get("rows", []):
            prior_fingerprints.update(fingerprints(row["text"]))
    if any(fingerprints(row["text"]) & prior_fingerprints for row in rows):
        raise RuntimeError("r2e sample unexpectedly overlaps a previously displayed review")

    for row in rows:
        row["human_review_status"] = "approved_sample"
        row["human_decision"] = "pass"
        row["reviewer"] = REVIEWER
        row["review_notes"] = NOTE
        row["training_eligible"] = row["split"] == "train"
    review["status"] = "human_review_approved_sample_only"
    review["approval"] = {
        "date": DATE,
        "reviewer_record": REVIEWER,
        "decision": "pass",
        "note": NOTE,
        "scope": "these 70 new sample rows only; other candidates remain unreviewed",
        "prior_displayed_review_fingerprint_overlap_count": 0,
    }
    save(review_path, review)

    markdown_path = batch / "review.md"
    markdown = markdown_path.read_text(encoding="utf-8")
    if markdown.count("人工结论：待审核") != 70:
        raise RuntimeError("r2e markdown decision count is not 70")
    markdown = markdown.replace("人工结论：待审核", "人工结论：通过")
    markdown = markdown.replace("审核人：\n", f"审核人：{REVIEWER}\n")
    markdown = markdown.replace("理由：\n", f"理由：{NOTE}\n")
    markdown = markdown.replace("# 全新来源隔离中文审核样本 r2e", "# 全新来源隔离中文审核样本 r2e（抽样审核通过）", 1)
    markdown_path.write_text(markdown, encoding="utf-8")

    manifest_path = batch / "manifest.json"
    manifest = load(manifest_path)
    approved_train_tokens = sum(int(row["tokens_with_eos"]) for row in rows if row["split"] == "train")
    approved_validation_tokens = sum(int(row["tokens_with_eos"]) for row in rows if row["split"] == "validation")
    manifest.update({
        "status": "sample_review_approved_unreviewed_candidates_excluded",
        "human_review_completed": True,
        "human_review_date": DATE,
        "human_reviewed_rows": len(rows),
        "sample_decision": "pass",
        "approved_sample_train_rows": sum(row["split"] == "train" for row in rows),
        "approved_sample_train_tokens": approved_train_tokens,
        "approved_sample_validation_rows": sum(row["split"] == "validation" for row in rows),
        "approved_sample_validation_tokens": approved_validation_tokens,
        "candidate_pool_admitted": False,
        "unreviewed_candidate_rows_admitted": 0,
        "training_ready": False,
        "training_started": False,
        "approval": {"date": DATE, "reviewer_record": REVIEWER, "decision": "pass", "note": NOTE},
    })
    manifest.setdefault("files", {})["review.json"] = digest(review_path)
    manifest["files"]["review.md"] = digest(markdown_path)
    save(manifest_path, manifest)

    # Recompute token totals from individually passed rows only. Older manifests
    # recorded whole pilot candidate totals as approved; correct that accounting.
    approved_pilots = [
        ("wikimedia-pilot-r1", "wikimedia"),
        ("licensed-prose-pilot-r1", "licensed_prose"),
        ("wikimedia-pilot-r2c", "wikimedia_r2c"),
        ("wikimedia-pilot-r2e", "wikimedia_r2e"),
    ]
    all_train_ids, all_validation_ids = {}, {}
    pilot_totals = {}
    for directory, key in approved_pilots:
        stats = approved_sample(cycle / directory / "review.json")
        pilot_totals[key] = {
            "reviewed_rows": stats["rows"],
            "approved_train_rows": stats["train_rows"],
            "approved_train_tokens": stats["train_tokens"],
            "approved_validation_rows": stats["validation_rows"],
            "approved_validation_tokens": stats["validation_tokens"],
            "scope": "individually passed review rows only; unreviewed candidates excluded",
        }
        for record_id in stats["train_ids"]:
            all_train_ids.setdefault(record_id, directory)
        for record_id in stats["validation_ids"]:
            all_validation_ids.setdefault(record_id, directory)
    unique_train_tokens = 0
    unique_validation_tokens = 0
    for directory, _ in approved_pilots:
        rows_in = load(cycle / directory / "review.json").get("rows", [])
        for row in rows_in:
            if row.get("human_decision") != "pass":
                continue
            if row.get("split") == "train" and all_train_ids.get(row["id"]) == directory:
                unique_train_tokens += int(row["tokens_with_eos"])
            if row.get("split") == "validation" and all_validation_ids.get(row["id"]) == directory:
                unique_validation_tokens += int(row["tokens_with_eos"])

    readiness_path = cycle / "corpus-readiness-r1.json"
    readiness = load(readiness_path)
    base_train = int(readiness["current_snapshot"]["training_tokens"])
    readiness["updated_date"] = DATE
    readiness["sample_reviewed_pilots"] = pilot_totals
    readiness["approved_candidate_pilots"] = {
        "reviewed_rows": sum(item["reviewed_rows"] for item in pilot_totals.values()),
        "approved_unique_train_rows": len(all_train_ids),
        "approved_unique_train_tokens": unique_train_tokens,
        "approved_unique_validation_rows": len(all_validation_ids),
        "approved_unique_validation_tokens": unique_validation_tokens,
        "combined_train_tokens_including_current_snapshot": base_train + unique_train_tokens,
        "remaining_unique_train_tokens_to_minimum": 2_000_000_000 - base_train - unique_train_tokens,
        "scope": "only individually passed review rows; no unreviewed pilot candidate counts toward admission",
    }
    readiness.pop("approved_candidate_totals", None)
    readiness.setdefault("pending_candidate_pilots", {}).pop("wikimedia_r2", None)
    readiness["pending_candidate_pilots"].pop("wikimedia_r2e", None)
    readiness["sample_reviewed_pilots"]["wikimedia_r2e"]["scope"] = "new 70-row sample passed; the remaining 677 candidate rows are unreviewed and excluded"
    readiness["decision"] = (
        "No foundation training. The r2e 70-row sample passed, but the remaining 677 candidates are unreviewed. "
        "Only individually passed samples are counted; approved material remains far below 2B unique training tokens "
        "and 1M source-independent validation tokens, and corpus balance requirements remain unmet."
    )
    readiness["training_ready"] = False
    save(readiness_path, readiness)

    status_path = cycle / "cycle-status-r1.json"
    status = load(status_path)
    status["updated_date"] = DATE
    status["status"] = "new_pilot_sample_approved_corpus_not_ready"
    status["foundation_training_allowed"] = False
    status["sft_allowed"] = False
    for key, pilot in status["candidate_pilots"].items():
        if key == "wikimedia":
            pilot["approved_train_tokens"] = pilot_totals["wikimedia"]["approved_train_tokens"]
            pilot["approved_validation_tokens"] = pilot_totals["wikimedia"]["approved_validation_tokens"]
            pilot["candidate_pool_admitted"] = False
            pilot["scope"] = "sample rows only; unreviewed candidates excluded from admitted token totals"
        elif key == "licensed_prose":
            pilot["approved_train_tokens"] = pilot_totals["licensed_prose"]["approved_train_tokens"]
            pilot["approved_validation_tokens"] = pilot_totals["licensed_prose"]["approved_validation_tokens"]
            pilot["candidate_pool_admitted"] = False
            pilot["scope"] = "sample rows only; unreviewed candidates excluded from admitted token totals"
    status["candidate_pilots"]["wikimedia_r2"] = {
        "path": "data/petlm/experiments/foundation-chinese-quality-cycle-r1/wikimedia-pilot-r2e/manifest.json",
        "review_path": "data/petlm/experiments/foundation-chinese-quality-cycle-r1/wikimedia-pilot-r2e/review.md",
        "status": "sample_review_approved_unreviewed_candidates_excluded",
        "training_source": "zhwikiversity",
        "independent_validation_source": "zhwikinews",
        "candidate_train_rows": manifest["counts"].get("zhwikiversity/train", 0),
        "candidate_train_tokens": manifest["tokens_with_eos"].get("zhwikiversity/train", 0),
        "candidate_validation_rows": manifest["counts"].get("zhwikinews/validation", 0),
        "candidate_validation_tokens": manifest["tokens_with_eos"].get("zhwikinews/validation", 0),
        "reviewed_rows": len(rows),
        "approved_train_rows": 40,
        "approved_train_tokens": approved_train_tokens,
        "approved_validation_rows": 30,
        "approved_validation_tokens": approved_validation_tokens,
        "human_review_status": "approved_sample_only",
        "human_review_date": DATE,
        "candidate_pool_admitted": False,
        "unreviewed_candidate_rows": 677,
        "training_ready": False,
        "training_started": False,
    }
    status.setdefault("artifacts", {})["wikimedia_r2"] = {
        "path": "data/petlm/experiments/foundation-chinese-quality-cycle-r1/wikimedia-pilot-r2e/manifest.json",
        "sha256": digest(manifest_path),
    }
    status["artifacts"]["corpus_readiness_audit"]["sha256"] = digest(readiness_path)
    status["next_action"] = (
        "The new 70-row r2e sample passed. Review remaining candidate material in future deduplicated batches, "
        "continue licensed source-diverse acquisition, and expand source-independent validation. Count only rows "
        "individually approved; do not train until every corpus admission threshold passes."
    )
    save(status_path, status)
    print(json.dumps({
        "r2e_approved_train_rows": 40,
        "r2e_approved_train_tokens": approved_train_tokens,
        "r2e_approved_validation_rows": 30,
        "r2e_approved_validation_tokens": approved_validation_tokens,
        "all_approved_unique_train_sample_tokens": unique_train_tokens,
        "combined_with_current_snapshot": base_train + unique_train_tokens,
        "remaining_to_2b": 2_000_000_000 - base_train - unique_train_tokens,
        "training_ready": False,
        "training_started": False,
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
