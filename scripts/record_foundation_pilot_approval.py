import argparse
import hashlib
import json
from pathlib import Path


APPROVAL_DATE = "2026-11-17"
REVIEWER = "user-confirmed-session-2026-11-17"
NOTE = "用户确认已完成人工逐条审核，结论为通过。"


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def approve_pilot(root: Path, directory: str) -> dict:
    pilot = root / directory
    review_md = pilot / "review.md"
    text = review_md.read_text(encoding="utf-8")
    pending = text.count("人工结论：待审核")
    if pending == 0 and "审核确认日期：2026-11-17" not in text:
        raise RuntimeError(f"No pending decisions found in {review_md}")
    text = text.replace("人工结论：待审核", "人工结论：通过")
    text = text.replace("审核人：\n", f"审核人：{REVIEWER}\n")
    text = text.replace("理由：\n", f"理由：{NOTE}\n")
    if "审核确认日期：2026-11-17" not in text:
        first_break = text.find("\n")
        text = (
            text[: first_break + 1]
            + f"\n审核确认日期：{APPROVAL_DATE}\n审核记录：{NOTE}\n"
            + text[first_break + 1 :]
        )
    review_md.write_text(text, encoding="utf-8")

    review_json_path = pilot / "review.json"
    review = read_json(review_json_path)
    review["status"] = "human_review_approved"
    review["approval"] = {
        "date": APPROVAL_DATE,
        "reviewer_record": REVIEWER,
        "decision": "pass",
        "note": NOTE,
        "scope": "source-stratified sample approval; not whole-corpus training authorization",
    }
    for row in review["rows"]:
        row["human_review_status"] = "approved"
        row["human_decision"] = "pass"
        row["reviewer"] = REVIEWER
        row["review_notes"] = NOTE
        row["training_eligible"] = row.get("split") == "train"
    write_json(review_json_path, review)

    manifest_path = pilot / "manifest.json"
    manifest = read_json(manifest_path)
    manifest["status"] = "sample_review_approved_candidate_pool_admitted"
    manifest["human_review_completed"] = True
    manifest["candidate_pool_admitted"] = True
    manifest["training_ready"] = False
    manifest["training_started"] = False
    manifest["approval"] = {
        "date": APPROVAL_DATE,
        "reviewer_record": REVIEWER,
        "decision": "pass",
        "reviewed_rows": len(review["rows"]),
        "scope": "pilot admission only; foundation corpus admission gate remains separate",
    }
    manifest.setdefault("files", {})["review.md"] = sha256(review_md)
    manifest["files"]["review.json"] = sha256(review_json_path)
    write_json(manifest_path, manifest)
    return {
        "rows": len(review["rows"]),
        "train_tokens": sum(
            int(value)
            for key, value in manifest.get("tokens_with_eos", {}).items()
            if key.endswith("/train")
        ),
        "validation_tokens": sum(
            int(value)
            for key, value in manifest.get("tokens_with_eos", {}).items()
            if key.endswith("/validation")
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    wiki = approve_pilot(root, "wikimedia-pilot-r1")
    prose = approve_pilot(root, "licensed-prose-pilot-r1")

    approved_train = wiki["train_tokens"] + prose["train_tokens"]
    approved_validation = wiki["validation_tokens"] + prose["validation_tokens"]
    base_train = 245_755_588
    target_train = 2_000_000_000

    readiness_path = root / "corpus-readiness-r1.json"
    readiness = read_json(readiness_path)
    readiness["updated_date"] = APPROVAL_DATE
    readiness["approved_candidate_pilots"] = {
        "reviewed_rows": wiki["rows"] + prose["rows"],
        "additional_unique_train_tokens": approved_train,
        "additional_validation_tokens": approved_validation,
        "combined_train_tokens_including_current_snapshot": base_train + approved_train,
        "remaining_unique_train_tokens_to_minimum": target_train
        - base_train
        - approved_train,
        "scope": "approved candidate pool only; not yet tokenized into a new foundation snapshot",
    }
    readiness["decision"] = (
        "No foundation training. Both source-stratified pilot reviews passed, but the "
        "combined approved pool remains far below the 2B unique-token minimum and source "
        "balance plus independent validation requirements are not yet satisfied."
    )
    readiness["training_ready"] = False
    write_json(readiness_path, readiness)

    status_path = root / "cycle-status-r1.json"
    status = read_json(status_path)
    status["status"] = "pilot_reviews_approved_corpus_acquisition_continues"
    status["updated_date"] = APPROVAL_DATE
    status["foundation_training_allowed"] = False
    status["sft_allowed"] = False
    status["candidate_pilots"]["status"] = "human_review_approved_not_foundation_ready"
    for key, result in (("wikimedia", wiki), ("licensed_prose", prose)):
        item = status["candidate_pilots"][key]
        item["human_review_status"] = "approved"
        item["human_review_date"] = APPROVAL_DATE
        item["reviewed_rows"] = result["rows"]
        item["approved_train_tokens"] = result["train_tokens"]
        item["approved_validation_tokens"] = result["validation_tokens"]
        item["candidate_pool_admitted"] = True
        item["training_ready"] = False
        item["training_started"] = False
    status["artifacts"]["corpus_readiness_audit"]["sha256"] = sha256(
        readiness_path
    )
    status["next_action"] = (
        "Continue bounded acquisition and screening of licensed natural Chinese sources; "
        "expand source-disjoint validation and recompute token/category/source totals. "
        "Do not train until every corpus admission threshold passes."
    )
    write_json(status_path, status)

    print(
        json.dumps(
            {
                "reviewed_rows": wiki["rows"] + prose["rows"],
                "approved_train_tokens": approved_train,
                "approved_validation_tokens": approved_validation,
                "combined_train_tokens": base_train + approved_train,
                "remaining_to_2b": target_train - base_train - approved_train,
                "training_ready": False,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
