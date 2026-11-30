"""Withdraw the first SeaTunnel pilot without deleting its evidence."""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from petlm.run import checksum

cycle = Path(sys.argv[1]) / "data/petlm/experiments/foundation-chinese-quality-cycle-r1"
batch = sys.argv[2] if len(sys.argv) > 2 else "seatunnel-docs-validation-r1"
pilot = cycle / batch
if batch == "seatunnel-docs-validation-r1":
    reason = "Only two rows survived and one is example-dependent; the architecture pages are dominated by short list fragments, so the sample is not representative enough for human review."
elif batch == "seatunnel-docs-validation-r1b":
    reason = "Only one of three rows is independently meaningful; the other rows depend on page-navigation context, so this selection is not representative enough for human review."
else:
    reason = "Final pre-review inspection found one context-dependent row and source line-wrap spaces; regenerate with stricter context filtering and formatting normalization before human review."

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
readiness["pending_candidate_pilots"][batch].update(
    status=manifest["status"], withdrawal_reason=reason, approved_tokens=0)
save(readiness_path, readiness)

status_path = cycle / "cycle-status-r1.json"
status = load(status_path)
status["candidate_pilots"][batch].update(status=manifest["status"], withdrawal_reason=reason)
status["artifacts"][batch]["sha256"] = checksum(manifest_path)
status["artifacts"]["corpus_readiness_audit"]["sha256"] = checksum(readiness_path)
status.update(status="validation_candidate_withdrawn_corpus_not_ready", foundation_training_allowed=False,
              sft_allowed=False, next_action="Create a new SeaTunnel validation-only selection from more continuous Chinese prose before human review.")
save(status_path, status)
print(json.dumps({"status": manifest["status"], "approved_tokens_added": 0, "training_started": False}))
