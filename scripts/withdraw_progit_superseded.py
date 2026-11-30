"""Withdraw a superseded Pro Git screening batch without changing approved totals."""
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
    batch = "progit-zh-validation-r1b"
    reason = "Superseded before human review by r1c, which applies stricter complete-sentence filtering; no rows from r1b were approved or used for training."
    pilot = cycle / batch
    manifest_path = pilot / "manifest.json"
    manifest = load(manifest_path)
    now = datetime.now(timezone.utc).isoformat()
    manifest.update(status="superseded_do_not_review_or_use", withdrawal_reason=reason,
                    superseded_by="progit-zh-validation-r1c", superseded_at_utc=now,
                    candidate_pool_admitted=False, training_ready=False, training_started=False,
                    approved_tokens_excluded=True)
    save(manifest_path, manifest)
    review_path = pilot / "review.json"
    if review_path.exists():
        review = load(review_path)
        review.update(status="superseded_before_human_review", withdrawal_reason=reason,
                      superseded_by="progit-zh-validation-r1c", superseded_at_utc=now)
        save(review_path, review)

    readiness_path = cycle / "corpus-readiness-r1.json"
    readiness = load(readiness_path)
    readiness.get("pending_candidate_pilots", {}).pop(batch, None)
    readiness["updated_date"] = datetime.now(timezone.utc).date().isoformat()
    readiness["training_ready"] = False
    save(readiness_path, readiness)

    status_path = cycle / "cycle-status-r1.json"
    status = load(status_path)
    if batch in status.get("candidate_pilots", {}):
        status["candidate_pilots"][batch].update(status=manifest["status"], withdrawal_reason=reason,
                                                   superseded_by="progit-zh-validation-r1c",
                                                   candidate_pool_admitted=False, training_ready=False,
                                                   training_started=False)
    if batch in status.get("artifacts", {}):
        status["artifacts"][batch]["sha256"] = checksum(manifest_path)
    status.setdefault("artifacts", {}).setdefault("corpus_readiness_audit", {})["sha256"] = checksum(readiness_path)
    status.update(updated_date=readiness["updated_date"], status="validation_candidate_pending_review_corpus_not_ready",
                  foundation_training_allowed=False, sft_allowed=False,
                  next_action="Review the 40 displayed Pro Git Chinese validation candidates in data/petlm/experiments/foundation-chinese-quality-cycle-r1/progit-zh-validation-r1c/review.md; training remains disabled.")
    save(status_path, status)
    print(json.dumps({"status": manifest["status"], "batch": batch,
                      "superseded_by": "progit-zh-validation-r1c", "training_started": False}, ensure_ascii=False))


if __name__ == "__main__":
    main()
