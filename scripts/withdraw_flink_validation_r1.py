"""Withdraw the low-quality Flink pilot without deleting its evidence."""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from petlm.run import checksum

cycle = Path(sys.argv[1]) / "data/petlm/experiments/foundation-chinese-quality-cycle-r1"
batch = "flink-docs-validation-r1"
pilot = cycle / batch
reason = "Only two candidates survived; technical English and external-document references limit natural Chinese quality and representativeness."

def load(path):
    return json.loads(path.read_text(encoding="utf-8"))

def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

manifest_path = pilot / "manifest.json"
review_path = pilot / "review.json"
manifest, review = load(manifest_path), load(review_path)
if manifest.get("status") != "pending_human_review" or review.get("status") != "pending_human_review":
    raise RuntimeError("Unexpected batch status; refusing withdrawal")
manifest.update(status="withdrawn_before_human_review_quality_screen_failure", withdrawal_reason=reason,
                candidate_pool_admitted=False, human_review_completed=False, training_started=False)
review.update(status="withdrawn_before_human_review", withdrawal_reason=reason)
save(review_path, review)
manifest.setdefault("files", {})["review.json"] = checksum(review_path)
save(manifest_path, manifest)
readiness_path = cycle / "corpus-readiness-r1.json"
readiness = load(readiness_path)
pending = readiness["pending_candidate_pilots"][batch]
pending.update(status=manifest["status"], withdrawal_reason=reason, approved_tokens=0)
save(readiness_path, readiness)
status_path = cycle / "cycle-status-r1.json"
status = load(status_path)
status["candidate_pilots"][batch].update(status=manifest["status"], withdrawal_reason=reason)
status["artifacts"][batch]["sha256"] = checksum(manifest_path)
status["artifacts"]["corpus_readiness_audit"]["sha256"] = checksum(readiness_path)
status.update(status="validation_candidate_withdrawn_corpus_not_ready", foundation_training_allowed=False, sft_allowed=False,
              next_action="Find natural Chinese from licensed, source-disjoint material and screen a new batch before human review.")
save(status_path, status)
print(json.dumps({"status": manifest["status"], "approved_tokens_added": 0, "training_started": False}))
