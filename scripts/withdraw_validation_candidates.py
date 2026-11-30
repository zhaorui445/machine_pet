"""Withdraw non-admissible validation candidates while preserving audit records."""
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from petlm.run import checksum


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    ledger = Path(sys.argv[1]).resolve()
    cycle = ledger / "data/petlm/experiments/foundation-chinese-quality-cycle-r1"
    reasons = {
        "composing-programs-zh-validation-r1": (
            "Post-review license audit found that the repository identifies the text only as CC BY-SA without specifying the version. The earlier CC-BY-SA-4.0 metadata was unsupported; admission is revoked and approved-token totals exclude this batch. The user's text-quality approval remains preserved as audit history."
        ),
        "pure-math-primer-validation-r1": (
            "Pre-review quality gate yielded only one standalone candidate, which is too small and unrepresentative for human review. Withdrawn before review and excluded from all approved totals."
        ),
    }
    readiness_path = cycle / "corpus-readiness-r1.json"
    readiness = load(readiness_path)
    status_path = cycle / "cycle-status-r1.json"
    status = load(status_path)
    for batch, reason in reasons.items():
        pilot = cycle / batch
        manifest_path = pilot / "manifest.json"
        review_path = pilot / "review.json"
        if not manifest_path.exists():
            continue
        manifest = load(manifest_path)
        manifest.update(status="withdrawn_before_admission_source_or_quality_gate",
                        withdrawal_reason=reason, admission_revoked_at_utc=datetime.now(timezone.utc).isoformat(),
                        candidate_pool_admitted=False, training_ready=False, training_started=False,
                        approved_tokens_excluded=True)
        save(manifest_path, manifest)
        if review_path.exists():
            review = load(review_path)
            review.update(status="withdrawn_before_admission", withdrawal_reason=reason,
                          admission_revoked_at_utc=manifest["admission_revoked_at_utc"])
            save(review_path, review)
        readiness.setdefault("pending_candidate_pilots", {}).pop(batch, None)
        readiness.setdefault("sample_reviewed_pilots", {}).pop(batch, None)
        if batch in status.get("candidate_pilots", {}):
            status["candidate_pilots"][batch].update(status=manifest["status"], withdrawal_reason=reason,
                                                       candidate_pool_admitted=False, training_ready=False,
                                                       training_started=False)
        if batch in status.get("artifacts", {}):
            status["artifacts"][batch]["sha256"] = checksum(manifest_path)

    pilots = [v for v in readiness.get("sample_reviewed_pilots", {}).values()
              if isinstance(v, dict) and "reviewed_rows" in v]
    train_rows = sum(v["approved_train_rows"] for v in pilots)
    train_tokens = sum(v["approved_train_tokens"] for v in pilots)
    validation_rows = sum(v["approved_validation_rows"] for v in pilots)
    validation_tokens = sum(v["approved_validation_tokens"] for v in pilots)
    base_train = int(readiness["current_snapshot"]["training_tokens"])
    readiness["approved_candidate_pilots"] = {
        "reviewed_rows": sum(v["reviewed_rows"] for v in pilots),
        "approved_unique_train_rows": train_rows, "approved_unique_train_tokens": train_tokens,
        "approved_unique_validation_rows": validation_rows,
        "approved_unique_validation_tokens": validation_tokens,
        "combined_train_tokens_including_current_snapshot": base_train + train_tokens,
        "remaining_unique_train_tokens_to_minimum": 2_000_000_000 - base_train - train_tokens,
        "scope": "only individually passed review rows with a valid source license and provenance; withdrawn batches are excluded"}
    readiness["updated_date"] = datetime.now(timezone.utc).date().isoformat()
    readiness["training_ready"] = False
    readiness["decision"] = "No foundation training. Source-license and quality gates remain unmet; foundation and SFT training remain disabled."
    save(readiness_path, readiness)
    status.update(updated_date=readiness["updated_date"], status="validation_candidates_withdrawn_corpus_not_ready",
                  foundation_training_allowed=False, sft_allowed=False)
    status.setdefault("artifacts", {}).setdefault("corpus_readiness_audit", {})["sha256"] = checksum(readiness_path)
    status["next_action"] = "Screen a new source with an exact, body-applicable license and enough standalone Chinese prose; no training is allowed."
    save(status_path, status)
    print(json.dumps({"withdrawn": list(reasons), "approved_unique_validation_tokens": validation_tokens,
                      "approved_unique_train_tokens": train_tokens, "training_started": False}, ensure_ascii=False))


if __name__ == "__main__":
    main()
