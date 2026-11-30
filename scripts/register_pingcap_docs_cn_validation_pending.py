"""Register TiDB Chinese docs r1d and withdraw its failed screening attempts."""
import hashlib
import json
from pathlib import Path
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
    pilot = cycle / "pingcap-docs-cn-validation-r1d"
    manifest_path = pilot / "manifest.json"
    manifest = load(manifest_path)
    if manifest.get("status") != "pending_human_review" or manifest.get("human_review_completed"):
        raise RuntimeError("TiDB r1d sample is not pending review")

    for revision in ("r1b", "r1c"):
        failed = cycle / f"pingcap-docs-cn-validation-{revision}"
        failed_manifest_path = failed / "manifest.json"
        if not failed_manifest_path.exists():
            continue
        failed_manifest = load(failed_manifest_path)
        failed_manifest.update(status="screened_out_quality_or_volume",
            candidate_pool_admitted=False, training_ready=False, training_started=False,
            human_review_completed=False,
            exclusion_note="This screening attempt produced too few rows or included incomplete/context-dependent text. It is not reviewable and is excluded from all counts.")
        save(failed_manifest_path, failed_manifest)
        failed_review_json = failed / "review.json"
        if failed_review_json.exists():
            failed_review = load(failed_review_json)
            failed_review["status"] = "screened_out_quality_or_volume"
            failed_review["scope"] = "Screening failed. Do not review or admit these rows."
            save(failed_review_json, failed_review)
        failed_review_md = failed / "review.md"
        if failed_review_md.exists():
            content = failed_review_md.read_text(encoding="utf-8")
            if not content.startswith("【筛查排除：不得审核或纳入】"):
                failed_review_md.write_text("【筛查排除：不得审核或纳入】\n\n" + content, encoding="utf-8")

    key = "pingcap_docs_cn_validation_r1d"
    relative = "data/petlm/experiments/foundation-chinese-quality-cycle-r1/pingcap-docs-cn-validation-r1d"
    readiness_path = cycle / "corpus-readiness-r1.json"
    readiness = load(readiness_path)
    readiness.setdefault("pending_candidate_pilots", {})[key] = {
        "path": f"{relative}/manifest.json", "source": "pingcap/docs-cn",
        "role": "validation_only", "rows": manifest["review_rows"],
        "candidate_validation_tokens": manifest["candidate_validation_tokens_with_eos"],
        "license": "CC-BY-SA-3.0-Unported", "status": "pending_human_review",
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
        "independent_validation_source_groups": ["pingcap/docs-cn"],
        "reviewed_rows": 0, "candidate_validation_rows": manifest["review_rows"],
        "candidate_validation_tokens": manifest["candidate_validation_tokens_with_eos"],
        "approved_train_rows": 0, "approved_train_tokens": 0,
        "approved_validation_rows": 0, "approved_validation_tokens": 0,
        "candidate_pool_admitted": False, "training_ready": False,
        "training_started": False,
    }
    status.setdefault("artifacts", {})[key] = {
        "path": f"{relative}/manifest.json", "sha256": sha256(manifest_path),
    }
    status["artifacts"]["corpus_readiness_audit"]["sha256"] = sha256(readiness_path)
    status["next_action"] = (
        "Individually review the 13 TiDB Chinese documentation validation candidates for prose quality and context independence. "
        "They remain excluded until accepted; foundation training and SFT remain blocked."
    )
    save(status_path, status)
    print(json.dumps({"registered": key, "rows": manifest["review_rows"],
        "tokens": manifest["candidate_validation_tokens_with_eos"],
        "approved_tokens_added": 0, "training_started": False}, ensure_ascii=False))


if __name__ == "__main__":
    main()
