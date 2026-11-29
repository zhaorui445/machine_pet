"""Approve a configured, displayed validation-only review batch."""
from datetime import date
import json
from pathlib import Path
import sqlite3
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from petlm.pretrain_increment import canonical_hashes
from petlm.run import checksum
from petlm.wikimedia_prose import fingerprints


CONFIGS = {
    "apisix-docs-validation-r1": {
        "rows": 5,
        "source": "apache/apisix",
        "label": "Apache APISIX 中文文档",
        "title": "Apache APISIX 中文文档独立验证候选审核批次 r1",
    },
    "otel-docs-validation-r1": {
        "rows": 9,
        "source": "open-telemetry/opentelemetry.io",
        "label": "OpenTelemetry 中文文档",
        "title": "OpenTelemetry 中文文档独立验证候选审核批次 r1",
    },
    "doris-docs-validation-r1": {
        "rows": 9,
        "source": "apache/doris-website",
        "label": "Apache Doris 中文文档",
        "title": "Apache Doris 中文文档独立验证候选审核批次 r1",
    },
    "dolphinscheduler-docs-validation-r1": {
        "rows": 5,
        "source": "apache/dolphinscheduler",
        "label": "Apache DolphinScheduler 中文文档",
        "title": "Apache DolphinScheduler 中文文档独立验证候选审核批次 r1",
    },
    "flink-docs-validation-r1": {
        "rows": 9,
        "source": "apache/flink",
        "label": "Apache Flink 中文文档",
        "title": "Apache Flink 中文文档独立验证候选审核批次 r1",
    },
    "seatunnel-docs-validation-r1d": {
        "rows": 6,
        "source": "apache/seatunnel",
        "label": "Apache SeaTunnel 中文文档",
        "title": "Apache SeaTunnel 中文文档独立验证候选审核批次 r1d",
    },
    "rust-book-zh-validation-r1e": {
        "rows": 9,
        "source": "KaiserY/trpl-zh-cn",
        "label": "Rust 中文教材",
        "title": "Rust 中文教材独立验证候选审核批次 r1e",
    },
    "composing-programs-zh-validation-r1": {
        "rows": 12,
        "source": "csfive/composing-programs-zh",
        "label": "Composing Programs 中文译本",
        "title": "Composing Programs 中文译本独立验证候选审核批次 r1",
    },
    "progit-zh-validation-r1c": {
        "rows": 40,
        "source": "progit/progit2-zh",
        "label": "Pro Git 第二版简体中文译本",
        "title": "Pro Git 简体中文独立验证候选审核批次 r1",
    },
    "joyful-pandas-validation-r1b": {
        "rows": 20,
        "source": "datawhalechina/joyful-pandas",
        "label": "Joyful-Pandas 中文教程（CC BY-NC-SA 4.0，非商业）",
        "title": "Joyful-Pandas 中文教程独立验证候选审核批次 r1",
    },
    "javaguide-validation-r1": {
        "rows": 15,
        "source": "Snailclimb/JavaGuide",
        "label": "JavaGuide 中文网络基础教程",
        "title": "JavaGuide 中文网络基础独立验证候选审核批次 r1",
    },
    "missing-semester-cn-validation-r1d": {
        "rows": 20,
        "source": "missing-semester-cn/missing-semester-cn.github.io",
        "label": "The Missing Semester 中文讲义（CC BY-NC-SA 4.0，非商业）",
        "title": "The Missing Semester 中文讲义独立验证候选审核批次 r1",
    },
    "glide-docs-validation-r1b": {
        "rows": 18,
        "source": "Muyangmin/glide-docs-cn",
        "label": "Glide 中文文档（CC BY 4.0，社区维护翻译）",
        "title": "Glide 中文文档独立验证候选审核批次 r1",
    },
    "macos-beginner-validation-r1": {
        "rows": 14,
        "source": "1em0ntea/macos-for-beginners",
        "label": "第一次用 Mac 中文入门教程（CC BY 4.0）",
        "title": "第一次用 Mac 中文独立验证候选审核批次 r1",
    },
    "xiangshan-innovation-validation-r1d": {
        "rows": 3,
        "source": "OpenXiangShan/XiangShan-doc",
        "label": "香山项目《我心中的创新》文章",
        "title": "香山项目《我心中的创新》独立验证候选审核批次 r1",
    },
}


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path: Path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    project, ledger, batch = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), sys.argv[3]
    if batch not in CONFIGS:
        raise ValueError(f"Unconfigured approval batch: {batch}")
    config = CONFIGS[batch]
    today = date.today().isoformat()
    reviewer = f"user-confirmed-session-{today}"
    note = f"用户确认本批 {config['rows']} 条 {config['label']}独立验证样本人工审核通过。"
    cycle = ledger / "data/petlm/experiments/foundation-chinese-quality-cycle-r1"
    pilot = cycle / batch
    review_path = pilot / "review.json"
    review = load(review_path)
    rows = review.get("rows", [])
    if review.get("status") != "pending_human_review" or len(rows) != config["rows"]:
        raise RuntimeError("Pending review state or exact row count does not match the configured batch")
    if any(row.get("split") != "validation" or row.get("human_decision") not in (None, "") for row in rows):
        raise RuntimeError("Unexpected split or partial review decision")
    if any(row.get("training_eligible") for row in rows):
        raise RuntimeError("Validation rows must remain ineligible for training")

    base = project / "data/petlm/prepared-chinese-v26r1-strict"
    meta = load(base / "clean-index.meta.json")
    if checksum(base / "manifest.json") != meta["snapshot_manifest_sha256"]:
        raise RuntimeError("Parent corpus manifest integrity check failed")
    db = sqlite3.connect((base / "clean-index.sqlite").resolve().as_uri() + "?mode=ro", uri=True)
    try:
        if any(db.execute("SELECT 1 FROM hashes WHERE full=? OR prefix=? LIMIT 1",
                          canonical_hashes(row["text"])).fetchone() for row in rows):
            raise RuntimeError("Parent corpus overlap detected")
    finally:
        db.close()

    history_files = [path for path in cycle.rglob("review.json") if path.resolve() != review_path.resolve()]
    historical, history_rows = set(), 0
    for path in history_files:
        prior = load(path)
        if "pending" in prior.get("status", ""):
            continue
        for old in prior.get("rows", []):
            if old.get("human_decision") in ("pass", "fail", "reject") and old.get("text"):
                historical.update(fingerprints(old["text"]))
                history_rows += 1
    if any(fingerprints(row["text"]) & historical for row in rows):
        raise RuntimeError("Historical review overlap detected")
    seen = set()
    for row in rows:
        current = fingerprints(row["text"])
        if current & seen:
            raise RuntimeError("Duplicate text inside the displayed batch")
        seen.update(current)

    for row in rows:
        row.update(human_review_status="approved_sample", human_decision="pass",
                   reviewer=reviewer, review_notes=note, training_eligible=False)
    review["status"] = "human_review_approved_sample_only"
    review["approval"] = {"date": today, "reviewer_record": reviewer, "decision": "pass", "note": note,
        "scope": f"these exact {len(rows)} displayed validation rows only; unsampled candidates remain unreviewed",
        "parent_full_prefix_overlap_count": 0, "historical_review_fingerprint_overlap_count": 0,
        "historical_review_files_checked": len(history_files), "historical_review_rows_checked": history_rows}
    save(review_path, review)

    review_md_path = pilot / "review.md"
    markdown = review_md_path.read_text(encoding="utf-8")
    if markdown.count("人工结论：待审核") != len(rows) or config["title"] not in markdown:
        raise RuntimeError("Markdown title or sample count does not match the configured batch")
    markdown = markdown.replace("人工结论：待审核", "人工结论：通过")
    markdown = markdown.replace("审核人：\n", f"审核人：{reviewer}\n")
    markdown = markdown.replace("理由：\n", f"理由：{note}\n")
    markdown = markdown.replace(config["title"], config["title"] + "（抽样审核通过）", 1)
    review_md_path.write_text(markdown, encoding="utf-8")

    approved_tokens = sum(int(row["tokens_with_eos"]) for row in rows)
    manifest_path = pilot / "manifest.json"
    manifest = load(manifest_path)
    manifest.update(status="sample_review_approved_unreviewed_candidates_excluded",
        human_review_completed=True, human_review_date=today, human_reviewed_rows=len(rows),
        sample_decision="pass", approved_sample_validation_rows=len(rows),
        approved_sample_validation_tokens=approved_tokens, candidate_pool_admitted=False,
        unreviewed_candidate_rows_admitted=0, training_ready=False, training_started=False,
        approval={"date": today, "reviewer_record": reviewer, "decision": "pass", "note": note,
                  "parent_full_prefix_overlap_count": 0, "historical_review_fingerprint_overlap_count": 0})
    manifest.setdefault("files", {})["review.json"] = checksum(review_path)
    manifest["files"]["review.md"] = checksum(review_md_path)
    save(manifest_path, manifest)

    readiness_path = cycle / "corpus-readiness-r1.json"
    readiness = load(readiness_path)
    readiness["updated_date"] = today
    pilots = readiness.setdefault("sample_reviewed_pilots", {})
    pilots[batch] = {"reviewed_rows": len(rows), "approved_train_rows": 0,
        "approved_train_tokens": 0, "approved_validation_rows": len(rows),
        "approved_validation_tokens": approved_tokens,
        "scope": "individually passed validation rows only; source remains validation-only"}
    totals = [item for item in pilots.values() if isinstance(item, dict) and "reviewed_rows" in item]
    train_rows = sum(item["approved_train_rows"] for item in totals)
    train_tokens = sum(item["approved_train_tokens"] for item in totals)
    validation_rows = sum(item["approved_validation_rows"] for item in totals)
    validation_tokens = sum(item["approved_validation_tokens"] for item in totals)
    base_train = int(readiness["current_snapshot"]["training_tokens"])
    readiness["approved_candidate_pilots"] = {
        "reviewed_rows": sum(item["reviewed_rows"] for item in totals),
        "approved_unique_train_rows": train_rows, "approved_unique_train_tokens": train_tokens,
        "approved_unique_validation_rows": validation_rows,
        "approved_unique_validation_tokens": validation_tokens,
        "combined_train_tokens_including_current_snapshot": base_train + train_tokens,
        "remaining_unique_train_tokens_to_minimum": 2_000_000_000 - base_train - train_tokens,
        "scope": "only individually passed review rows; no unreviewed pilot candidate counts toward admission"}
    readiness.setdefault("pending_candidate_pilots", {}).pop(batch, None)
    readiness["decision"] = (
        f"No foundation training. The {config['label']} sample passed as validation-only material; "
        "the 1M independent-validation-token, 2B unique training-token, source diversity and corpus balance gates remain unmet.")
    readiness["training_ready"] = False
    save(readiness_path, readiness)

    status_path = cycle / "cycle-status-r1.json"
    status = load(status_path)
    status.update(updated_date=today, status="new_validation_sample_approved_corpus_not_ready",
                  foundation_training_allowed=False, sft_allowed=False)
    relative = f"data/petlm/experiments/foundation-chinese-quality-cycle-r1/{batch}"
    status.setdefault("candidate_pilots", {})[batch] = {
        "path": f"{relative}/manifest.json", "review_path": f"{relative}/review.md",
        "status": manifest["status"], "training_source_groups": [],
        "independent_validation_source_groups": [config["source"]], "reviewed_rows": len(rows),
        "approved_train_rows": 0, "approved_train_tokens": 0,
        "approved_validation_rows": len(rows), "approved_validation_tokens": approved_tokens,
        "candidate_pool_admitted": False, "training_ready": False, "training_started": False}
    status.setdefault("artifacts", {})[batch] = {
        "path": f"{relative}/manifest.json", "sha256": checksum(manifest_path)}
    status["artifacts"]["corpus_readiness_audit"]["sha256"] = checksum(readiness_path)
    status["next_action"] = (
        f"The {config['label']} validation sample passed. Continue adding source-disjoint licensed validation material; "
        "foundation training remains blocked until corpus admission thresholds pass.")
    save(status_path, status)
    print(json.dumps({"approved_validation_rows": len(rows), "approved_validation_tokens": approved_tokens,
        "approved_unique_train_tokens": train_tokens, "approved_unique_validation_tokens": validation_tokens,
        "training_ready": False, "training_started": False}, ensure_ascii=False))


if __name__ == "__main__":
    main()
