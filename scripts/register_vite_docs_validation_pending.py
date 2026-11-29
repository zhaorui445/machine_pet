"""Register the Vite Chinese documentation sample and withdraw failed RBE trials."""
import hashlib
import json
from pathlib import Path
import sys


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path: Path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha256(path: Path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    root = Path(sys.argv[1]).resolve()
    cycle = root / "data/petlm/experiments/foundation-chinese-quality-cycle-r1"
    batch = cycle / "vite-docs-validation-r1"
    manifest_path = batch / "manifest.json"
    manifest = load(manifest_path)
    if manifest.get("status") != "pending_human_review" or manifest.get("human_review_completed"):
        raise RuntimeError("Vite sample is not pending human review")

    readiness_path = cycle / "corpus-readiness-r1.json"
    readiness = load(readiness_path)
    key = "vite_docs_validation_r1"
    relative = "data/petlm/experiments/foundation-chinese-quality-cycle-r1/vite-docs-validation-r1"
    readiness.setdefault("pending_candidate_pilots", {})[key] = {
        "path": f"{relative}/manifest.json", "source": "vitejs/docs-cn",
        "role": "validation_only", "rows": manifest["review_rows"],
        "candidate_validation_tokens": manifest["candidate_validation_tokens_with_eos"],
        "license": "CC-BY-NC-SA-4.0", "status": "pending_human_review",
        "commercial_use_allowed": False, "approved_tokens": 0, "training_started": False,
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
        "independent_validation_source_groups": ["vitejs/docs-cn"],
        "reviewed_rows": 0, "candidate_validation_rows": manifest["review_rows"],
        "candidate_validation_tokens": manifest["candidate_validation_tokens_with_eos"],
        "approved_train_rows": 0, "approved_train_tokens": 0,
        "approved_validation_rows": 0, "approved_validation_tokens": 0,
        "candidate_pool_admitted": False, "training_ready": False, "training_started": False,
        "commercial_use_allowed": False, "license": "CC-BY-NC-SA-4.0",
    }
    status.setdefault("artifacts", {})[key] = {
        "path": f"{relative}/manifest.json", "sha256": sha256(manifest_path),
    }
    status["artifacts"]["corpus_readiness_audit"]["sha256"] = sha256(readiness_path)
    status["next_action"] = (
        "Individually review the 16 Vite Chinese documentation validation candidates. "
        "The CC BY-NC-SA 4.0 sample is noncommercial only and remains excluded pending review; "
        "foundation training and SFT remain blocked."
    )
    save(status_path, status)

    for revision in ("r1b", "r1c"):
        failed = cycle / f"rust-by-example-cn-validation-{revision}"
        failed_manifest_path = failed / "manifest.json"
        if not failed_manifest_path.exists():
            continue
        failed_manifest = load(failed_manifest_path)
        failed_manifest.update(status="screened_out_quality_extraction",
            candidate_pool_admitted=False, training_ready=False, training_started=False,
            human_review_completed=False,
            exclusion_note="The extraction left incomplete or incoherent prose and produced too few usable tokens; not submitted for human review.")
        save(failed_manifest_path, failed_manifest)
        review_json = failed / "review.json"
        if review_json.exists():
            review = load(review_json)
            review["status"] = "screened_out_quality_extraction"
            review["scope"] = "Screening failed. Do not review or admit these rows."
            save(review_json, review)
        review_md = failed / "review.md"
        if review_md.exists():
            content = review_md.read_text(encoding="utf-8")
            if not content.startswith("【筛查排除：不得审核或纳入】"):
                review_md.write_text("【筛查排除：不得审核或纳入】\n\n" + content, encoding="utf-8")

    save(status_path, status)
    print(json.dumps({"registered": key, "rows": manifest["review_rows"],
        "tokens": manifest["candidate_validation_tokens_with_eos"],
        "commercial_use_allowed": False, "training_started": False}, ensure_ascii=False))


if __name__ == "__main__":
    main()
