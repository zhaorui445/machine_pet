import hashlib
import json
from pathlib import Path
import shutil
import sys


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    project = Path(sys.argv[1]).resolve()
    script = Path(sys.argv[2]).resolve()
    cycle = project / "data/petlm/experiments/foundation-chinese-quality-cycle-r1"
    batch = cycle / "wikimedia-pilot-r2e"
    manifest_path = batch / "manifest.json"
    manifest = read(manifest_path)
    if manifest.get("training_started") is not False or manifest.get("training_ready") is not False:
        raise RuntimeError("Refusing to register a batch that is not marked pending/no-training")
    local_script = batch / "screening-source.py"
    shutil.copy2(script, local_script)
    manifest.setdefault("files", {})[local_script.name] = digest(local_script)
    write(manifest_path, manifest)

    for old_name in ("wikimedia-pilot-r2", "wikimedia-pilot-r2b", "wikimedia-pilot-r2c", "wikimedia-pilot-r2d"):
        old_manifest_path = cycle / old_name / "manifest.json"
        if not old_manifest_path.is_file():
            continue
        old_manifest = read(old_manifest_path)
        old_manifest["status"] = "superseded_do_not_review_or_use"
        old_manifest["superseded_by"] = "wikimedia-pilot-r2e"
        old_manifest["training_ready"] = False
        old_manifest["training_started"] = False
        write(old_manifest_path, old_manifest)

    status_path = cycle / "cycle-status-r1.json"
    status = read(status_path)
    status["updated_date"] = "2026-11-17"
    status["status"] = "new_source_disjoint_pilot_pending_human_review_corpus_not_ready"
    status["foundation_training_allowed"] = False
    status["sft_allowed"] = False
    status.setdefault("candidate_pilots", {})["wikimedia_r2"] = {
        "path": "data/petlm/experiments/foundation-chinese-quality-cycle-r1/wikimedia-pilot-r2e/manifest.json",
        "review_path": "data/petlm/experiments/foundation-chinese-quality-cycle-r1/wikimedia-pilot-r2e/review.md",
        "status": "pending_human_review_not_training_eligible",
        "training_source": "zhwikiversity",
        "independent_validation_source": "zhwikinews",
        "previous_review_sample_overlap_count": manifest.get("previous_review_sample_overlap_count"),
        "review_rows": manifest["review_rows"],
        "candidate_train_rows": manifest["counts"].get("zhwikiversity/train", 0),
        "candidate_train_tokens": manifest["tokens_with_eos"].get("zhwikiversity/train", 0),
        "candidate_validation_rows": manifest["counts"].get("zhwikinews/validation", 0),
        "candidate_validation_tokens": manifest["tokens_with_eos"].get("zhwikinews/validation", 0),
        "human_review_completed": False,
        "training_ready": False,
        "training_started": False,
    }
    status.setdefault("artifacts", {})["wikimedia_r2"] = {
        "path": "data/petlm/experiments/foundation-chinese-quality-cycle-r1/wikimedia-pilot-r2e/manifest.json",
        "sha256": digest(manifest_path),
    }
    status["next_action"] = (
        "Review all 70 stratified samples in wikimedia-pilot-r2e/review.md. "
        "The remaining candidate records have not been individually reviewed. Continue acquiring "
        "additional licensed, source-diverse natural Chinese text; no training until all "
        "corpus admission thresholds and independent validation requirements pass."
    )
    write(status_path, status)

    readiness_path = cycle / "corpus-readiness-r1.json"
    readiness = read(readiness_path)
    readiness.setdefault("pending_candidate_pilots", {})["wikimedia_r2"] = {
        "review_rows": manifest["review_rows"],
        "candidate_train_rows": manifest["counts"].get("zhwikiversity/train", 0),
        "candidate_train_tokens": manifest["tokens_with_eos"].get("zhwikiversity/train", 0),
        "candidate_validation_rows": manifest["counts"].get("zhwikinews/validation", 0),
        "candidate_validation_tokens": manifest["tokens_with_eos"].get("zhwikinews/validation", 0),
        "human_review_status": "pending",
        "eligible_tokens_counted_toward_admission": 0,
    }
    readiness["decision"] = (
        "No foundation training. The new Wikimedia pilot is pending human review and is "
        "not counted toward corpus admission; the existing corpus remains far below the "
        "2B unique-token minimum and source-balance requirements."
    )
    readiness["training_ready"] = False
    write(readiness_path, readiness)
    status["artifacts"]["corpus_readiness_audit"]["sha256"] = digest(readiness_path)
    write(status_path, status)
    print(json.dumps({
        "pilot_manifest_sha256": digest(manifest_path),
        "review_rows": manifest["review_rows"],
        "train_tokens_pending": manifest["tokens_with_eos"].get("zhwikiversity/train", 0),
        "validation_tokens_pending": manifest["tokens_with_eos"].get("zhwikinews/validation", 0),
        "training_ready": readiness["training_ready"],
        "training_started": manifest["training_started"],
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
