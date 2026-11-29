import hashlib
import json
from pathlib import Path
import re
import sys


DATE = "2026-11-17"
REVIEWER = "user-confirmed-session-2026-11-17"
NOTE = "用户确认本批 70 条 r2f 新样本人工审核通过。"


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path: Path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def fingerprints(text: str):
    normalized = "".join(text.split())
    pieces = [normalized, normalized[:300]]
    pieces.extend("".join(part.split()) for part in text.splitlines() if len("".join(part.split())) >= 80)
    pieces.extend("".join(part.split()) for part in re.split(r"[。！？!?\n]+", text) if len("".join(part.split())) >= 40)
    return {hashlib.sha256(piece.encode("utf-8")).hexdigest() for piece in pieces}


def approved_sample(path: Path):
    rows = load(path)["rows"]
    passed = [row for row in rows if row.get("human_decision") == "pass"]
    train = [row for row in passed if row.get("split") == "train"]
    validation = [row for row in passed if row.get("split") == "validation"]
    return {
        "reviewed_rows": len(passed),
        "approved_train_rows": len(train),
        "approved_train_tokens": sum(int(row["tokens_with_eos"]) for row in train),
        "approved_validation_rows": len(validation),
        "approved_validation_tokens": sum(int(row["tokens_with_eos"]) for row in validation),
        "train_ids": {row["id"] for row in train},
        "validation_ids": {row["id"] for row in validation},
    }


def main():
    project = Path(sys.argv[1]).resolve()
    cycle = project / "data/petlm/experiments/foundation-chinese-quality-cycle-r1"
    batch = cycle / "wikimedia-pilot-r2f"
    review_path = batch / "review.json"
    review = load(review_path)
    rows = review["rows"]
    if len(rows) != 70 or sum(row.get("split") == "train" for row in rows) != 40 or sum(row.get("split") == "validation" for row in rows) != 30:
        raise RuntimeError("Unexpected r2f sample shape; expected 40 train and 30 validation rows")
    if any(row.get("human_decision") not in (None, "") for row in rows):
        raise RuntimeError("Review has existing partial decisions; refusing to overwrite")
    prior_files = [
        cycle / "wikimedia-pilot-r1/review.json",
        cycle / "licensed-prose-pilot-r1/review.json",
        cycle / "wikimedia-pilot-r2c/review.json",
        cycle / "wikimedia-pilot-r2d/review.json",
        cycle / "wikimedia-pilot-r2e/review.json",
    ]
    prior_rows = [row for path in prior_files if path.is_file() for row in load(path).get("rows", [])]
    prior_fingerprints = set().union(*(fingerprints(row["text"]) for row in prior_rows)) if prior_rows else set()
    if any(fingerprints(row["text"]) & prior_fingerprints for row in rows):
        raise RuntimeError("r2f sample unexpectedly overlaps a previously displayed review")

    for row in rows:
        row.update(human_review_status="approved_sample", human_decision="pass", reviewer=REVIEWER,
                   review_notes=NOTE, training_eligible=row["split"] == "train")
    review["status"] = "human_review_approved_sample_only"
    review["approval"] = {
        "date": DATE, "reviewer_record": REVIEWER, "decision": "pass", "note": NOTE,
        "scope": "these 70 r2f sample rows only; all other candidate rows remain unreviewed",
        "prior_displayed_review_fingerprint_overlap_count": 0,
    }
    save(review_path, review)

    markdown_path = batch / "review.md"
    markdown = markdown_path.read_text(encoding="utf-8")
    if markdown.count("人工结论：待审核") != 70:
        raise RuntimeError("r2f markdown decision count is not 70")
    markdown = markdown.replace("人工结论：待审核", "人工结论：通过")
    markdown = markdown.replace("审核人：\n", f"审核人：{REVIEWER}\n")
    markdown = markdown.replace("理由：\n", f"理由：{NOTE}\n")
    markdown = markdown.replace("# 新来源隔离中文审核样本 r2f", "# 新来源隔离中文审核样本 r2f（抽样审核通过）", 1)
    markdown_path.write_text(markdown, encoding="utf-8")

    manifest_path = batch / "manifest.json"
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
        "approval": {"date": DATE, "reviewer_record": REVIEWER, "decision": "pass", "note": NOTE},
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
    ]
    pilot_totals = {}
    unique_train_ids, unique_validation_ids = {}, {}
    for directory, key in approved_pilots:
        stats = approved_sample(cycle / directory / "review.json")
        pilot_totals[key] = {name: stats[name] for name in (
            "reviewed_rows", "approved_train_rows", "approved_train_tokens",
            "approved_validation_rows", "approved_validation_tokens")}
        pilot_totals[key]["scope"] = "individually passed review rows only; unreviewed candidates excluded"
        for record_id in stats["train_ids"]:
            unique_train_ids.setdefault(record_id, directory)
        for record_id in stats["validation_ids"]:
            unique_validation_ids.setdefault(record_id, directory)

    unique_train_tokens = 0
    unique_validation_tokens = 0
    for directory, _ in approved_pilots:
        for row in load(cycle / directory / "review.json").get("rows", []):
            if row.get("human_decision") != "pass":
                continue
            if row.get("split") == "train" and unique_train_ids.get(row["id"]) == directory:
                unique_train_tokens += int(row["tokens_with_eos"])
            if row.get("split") == "validation" and unique_validation_ids.get(row["id"]) == directory:
                unique_validation_tokens += int(row["tokens_with_eos"])

    readiness_path = cycle / "corpus-readiness-r1.json"
    readiness = load(readiness_path)
    base_train = int(readiness["current_snapshot"]["training_tokens"])
    readiness["updated_date"] = DATE
    readiness["sample_reviewed_pilots"] = pilot_totals
    readiness["approved_candidate_pilots"] = {
        "reviewed_rows": sum(item["reviewed_rows"] for item in pilot_totals.values()),
        "approved_unique_train_rows": len(unique_train_ids),
        "approved_unique_train_tokens": unique_train_tokens,
        "approved_unique_validation_rows": len(unique_validation_ids),
        "approved_unique_validation_tokens": unique_validation_tokens,
        "combined_train_tokens_including_current_snapshot": base_train + unique_train_tokens,
        "remaining_unique_train_tokens_to_minimum": 2_000_000_000 - base_train - unique_train_tokens,
        "scope": "only individually passed review rows; no unreviewed pilot candidate counts toward admission",
    }
    readiness["decision"] = (
        "No foundation training. r2f 70-row sample passed, but the remaining 677 candidate rows remain unreviewed. "
        "Only individually passed samples are counted; approved material remains far below 2B unique train tokens "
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
    status.setdefault("candidate_pilots", {})["wikimedia_r2f"] = {
        "path": "data/petlm/experiments/foundation-chinese-quality-cycle-r1/wikimedia-pilot-r2f/manifest.json",
        "review_path": "data/petlm/experiments/foundation-chinese-quality-cycle-r1/wikimedia-pilot-r2f/review.md",
        "status": manifest["status"], "training_source": "zhwikiversity",
        "independent_validation_source": "zhwikinews", "reviewed_rows": len(rows),
        "approved_train_rows": len(train), "approved_train_tokens": manifest["approved_sample_train_tokens"],
        "approved_validation_rows": len(validation),
        "approved_validation_tokens": manifest["approved_sample_validation_tokens"],
        "candidate_pool_admitted": False, "unreviewed_candidate_rows": 677,
        "training_ready": False, "training_started": False,
    }
    status.setdefault("artifacts", {})["corpus_readiness_audit"]["sha256"] = digest(readiness_path)
    status["artifacts"]["wikimedia_r2f"] = {"path": str(manifest_path.relative_to(project)).replace("\\", "/"),
                                                   "sha256": digest(manifest_path)}
    status["next_action"] = (
        "The r2f 70-row sample passed. Continue deduplicated screening and acquisition from additional licensed sources, "
        "especially new source groups for independent validation. Count only individually approved rows; do not train "
        "until every corpus admission threshold passes."
    )
    save(status_path, status)
    print(json.dumps({
        "r2f_approved_train_rows": len(train),
        "r2f_approved_train_tokens": manifest["approved_sample_train_tokens"],
        "r2f_approved_validation_rows": len(validation),
        "r2f_approved_validation_tokens": manifest["approved_sample_validation_tokens"],
        "all_approved_unique_train_tokens": unique_train_tokens,
        "all_approved_unique_validation_tokens": unique_validation_tokens,
        "combined_with_current_snapshot": base_train + unique_train_tokens,
        "training_ready": False, "training_started": False,
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
