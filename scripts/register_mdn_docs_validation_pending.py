"""Register the final, pending MDN Chinese documentation validation sample."""
import hashlib
import json
from pathlib import Path
import re
import sys


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path: Path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha256(path: Path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    root = Path(sys.argv[1]).resolve()
    cycle = root / "data/petlm/experiments/foundation-chinese-quality-cycle-r1"
    key = "mdn_docs_validation_r1b"
    relative = "data/petlm/experiments/foundation-chinese-quality-cycle-r1/mdn-docs-validation-r1b"
    pilot = cycle / "mdn-docs-validation-r1b"
    review_path = pilot / "review.md"
    markdown = review_path.read_text(encoding="utf-8")
    markdown = markdown.replace("# MDN 中文文档独立验证候选审核批次 r1\n",
                                "# MDN 中文文档独立验证候选审核批次 r1b\n", 1)
    markdown = re.sub(r"MDN-ZH-R1-(\d{3})", r"MDN-ZH-R1B-\1", markdown)
    review_path.write_text(markdown, encoding="utf-8")

    manifest_path = pilot / "manifest.json"
    manifest = load(manifest_path)
    if manifest.get("status") != "pending_human_review" or manifest.get("human_review_completed"):
        raise RuntimeError("MDN sample is not pending review")
    manifest["batch_revision"] = "r1b"
    manifest.setdefault("files", {})["review.md"] = sha256(review_path)
    save(manifest_path, manifest)

    readiness_path = cycle / "corpus-readiness-r1.json"
    readiness = load(readiness_path)
    readiness.setdefault("pending_candidate_pilots", {})[key] = {
        "path": f"{relative}/manifest.json", "source": "mdn/translated-content",
        "role": "validation_only", "rows": manifest["review_rows"],
        "candidate_validation_tokens": manifest["candidate_validation_tokens_with_eos"],
        "license": "CC-BY-SA-2.5", "status": "pending_human_review",
        "approved_tokens": 0, "training_started": False,
    }
    save(readiness_path, readiness)

    status_path = cycle / "cycle-status-r1.json"
    status = load(status_path)
    status["status"] = "validation_candidate_pending_review_corpus_not_ready"
    status["foundation_training_allowed"] = False
    status["sft_allowed"] = False
    status.setdefault("candidate_pilots", {})[key] = {
        "path": f"{relative}/manifest.json", "review_path": f"{relative}/review.md",
        "status": "pending_human_review", "training_source_groups": [],
        "independent_validation_source_groups": ["mdn/translated-content"],
        "reviewed_rows": 0, "candidate_validation_rows": manifest["review_rows"],
        "candidate_validation_tokens": manifest["candidate_validation_tokens_with_eos"],
        "approved_train_rows": 0, "approved_train_tokens": 0,
        "approved_validation_rows": 0, "approved_validation_tokens": 0,
        "candidate_pool_admitted": False, "training_ready": False, "training_started": False,
    }
    status.setdefault("artifacts", {})[key] = {
        "path": f"{relative}/manifest.json", "sha256": sha256(manifest_path),
    }
    status["artifacts"]["corpus_readiness_audit"]["sha256"] = sha256(readiness_path)
    status["next_action"] = (
        "Review the six displayed MDN Chinese documentation validation candidates. "
        "They remain excluded from approved totals until individually accepted; foundation training remains blocked."
    )
    save(status_path, status)
    print(json.dumps({"status": "pending_human_review", "batch": key,
        "rows": manifest["review_rows"], "tokens": manifest["candidate_validation_tokens_with_eos"],
        "approved_tokens_added": 0, "training_started": False}, ensure_ascii=False))


if __name__ == "__main__":
    main()
