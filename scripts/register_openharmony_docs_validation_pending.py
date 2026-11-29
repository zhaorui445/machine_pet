"""Register the final, pending OpenHarmony Chinese validation sample."""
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
    key = "openharmony_docs_validation_r1d"
    relative = "data/petlm/experiments/foundation-chinese-quality-cycle-r1/openharmony-docs-validation-r1d"
    pilot = cycle / "openharmony-docs-validation-r1d"

    review_path = pilot / "review.md"
    markdown = review_path.read_text(encoding="utf-8")
    markdown = markdown.replace("# OpenHarmony 中文文档独立验证候选审核批次 r1\n",
                                "# OpenHarmony 中文文档独立验证候选审核批次 r1d\n", 1)
    markdown = re.sub(r"OH-ZH-R1-(\d{3})", r"OH-ZH-R1D-\1", markdown)
    review_path.write_text(markdown, encoding="utf-8")

    manifest_path = pilot / "manifest.json"
    manifest = load(manifest_path)
    if manifest.get("status") != "pending_human_review" or manifest.get("human_review_completed"):
        raise RuntimeError("OpenHarmony sample is not pending review")
    manifest["batch_revision"] = "r1d"
    manifest.setdefault("files", {})["review.md"] = sha256(review_path)
    save(manifest_path, manifest)

    # Keep exploratory extraction attempts auditable, but make their rejection explicit.
    for revision in ("r1", "r1b", "r1c"):
        earlier = cycle / f"openharmony-docs-validation-{revision}"
        earlier_manifest = earlier / "manifest.json"
        if earlier_manifest.exists():
            item = load(earlier_manifest)
            item.update(status="screened_out_quality_extraction",
                        candidate_pool_admitted=False, training_ready=False,
                        training_started=False, human_review_completed=False,
                        superseded_by="openharmony-docs-validation-r1d",
                        exclusion_note="Exploratory extraction contained table/list fragments and was not submitted for human review.")
            save(earlier_manifest, item)
            earlier_review = earlier / "review.md"
            if earlier_review.exists():
                text = earlier_review.read_text(encoding="utf-8")
                if not text.startswith("【筛查排除】"):
                    earlier_review.write_text("【筛查排除：不属于待审核批次；请勿审批。】\n\n" + text, encoding="utf-8")

    # The Kubernetes documentation extraction attempts were also rejected before review.
    for revision in ("r1", "r1b"):
        earlier = cycle / f"kubernetes-docs-validation-{revision}"
        earlier_manifest = earlier / "manifest.json"
        if earlier_manifest.exists():
            item = load(earlier_manifest)
            item.update(status="screened_out_quality_extraction",
                        candidate_pool_admitted=False, training_ready=False,
                        training_started=False, human_review_completed=False,
                        superseded_by="openharmony-docs-validation-r1d",
                        exclusion_note="Exploratory extraction left missing terms and incoherent sentences; not submitted for human review.")
            save(earlier_manifest, item)
            earlier_review = earlier / "review.md"
            if earlier_review.exists():
                text = earlier_review.read_text(encoding="utf-8")
                if not text.startswith("【筛查排除】"):
                    earlier_review.write_text("【筛查排除：不属于待审核批次；请勿审批。】\n\n" + text, encoding="utf-8")

    readiness_path = cycle / "corpus-readiness-r1.json"
    readiness = load(readiness_path)
    readiness.setdefault("pending_candidate_pilots", {})[key] = {
        "path": f"{relative}/manifest.json", "source": "openharmony/docs",
        "role": "validation_only", "rows": manifest["review_rows"],
        "candidate_validation_tokens": manifest["candidate_validation_tokens_with_eos"],
        "license": "CC-BY-4.0", "status": "pending_human_review",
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
        "independent_validation_source_groups": ["openharmony/docs"],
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
        "Review the two displayed OpenHarmony Chinese documentation validation samples. "
        "They remain excluded from approved totals until accepted; foundation training remains blocked."
    )
    save(status_path, status)
    print(json.dumps({"status": "pending_human_review", "batch": key,
        "rows": manifest["review_rows"], "tokens": manifest["candidate_validation_tokens_with_eos"],
        "approved_tokens_added": 0, "training_started": False}, ensure_ascii=False))


if __name__ == "__main__":
    main()
