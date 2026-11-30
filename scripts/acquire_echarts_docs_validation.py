"""Acquire a small, pinned Apache ECharts Chinese tutorial validation pilot."""
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sqlite3
import sys
from urllib.request import Request, urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import sentencepiece as spm
from petlm.foundation_diagnostics import compact
from petlm.pretrain_increment import canonical_hashes, PHONE, EMAIL, CN_ID, CARD, PRIVATE_DETAIL
from petlm.run import checksum
from petlm.wikimedia_prose import fingerprints, normalize
from acquire_dubbo_docs_validation import sha, digest, save, fetch, clean_blocks, quality_reason as base_quality_reason


REPO = "apache/echarts-doc"
COMMIT = "2e15d7c7321dce0c62fda00b8d2426c171bd8b0a"
LICENSE = "Apache-2.0"
LICENSE_URL = "https://www.apache.org/licenses/LICENSE-2.0"
ATTRIBUTION = "Apache ECharts project and documentation contributors"
BATCH = "echarts-docs-validation-r1c"
FILES = ["zh/tutorial/basic-concepts-overview.md", "zh/tutorial/dataset.md", "zh/tutorial/data-transform.md"]
MAX_ROWS = 9


def quality_reason(text: str):
    if re.match(r"^(?:上面|下面|上述|这种|此前|前面|如下|如上)", text):
        return "context_dependent"
    if re.search(r"下面各种信息|上面已经出现|他们映射成", text):
        return "context_or_wording_defect"
    if re.search(r"\bTM\b|™|®", text):
        return "trademark_marking"
    if re.search(r"关系数据数据库|他们的数据", text):
        return "obvious_wording_defect"
    return base_quality_reason(text)


def main():
    project, ledger = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
    cycle = ledger / "data/petlm/experiments/foundation-chinese-quality-cycle-r1"
    output = cycle / BATCH
    if (output / "manifest.json").exists():
        raise FileExistsError(output)
    output.mkdir(parents=True, exist_ok=True)

    partition = {"kind": "apache_echarts_chinese_docs_validation_partition_r1",
        "status": "validation_role_fixed_before_text_download",
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "training_sources": [], "validation_sources": [REPO], "test_sources": [],
        "source_group_rule": "This pinned Apache ECharts official Chinese tutorial source group is validation-only and cannot be used for training.",
        "source": {"repo": REPO, "commit": COMMIT, "role": "validation_only", "license": LICENSE,
            "license_url": LICENSE_URL, "attribution": ATTRIBUTION, "files": FILES,
            "content_scope": "Original Chinese tutorial prose only; examples, code, links, images, and third-party material excluded."},
        "training_started": False}
    partition_path = output / "source-partition-r1.json"
    save(partition_path, partition)
    selection = {"kind": "fixed_apache_echarts_chinese_validation_selection_r1",
        "fixed_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_partition_sha256": digest(partition_path),
        "documents": [{"repo": REPO, "commit": COMMIT, "path": p,
            "role": "validation_only", "source_group": REPO, "license": LICENSE} for p in FILES]}
    selection_path = output / "source-selection-r1.json"
    save(selection_path, selection)

    base_url = f"https://raw.githubusercontent.com/{REPO}/{COMMIT}"
    evidence_dir = output / "license-evidence"
    evidence_dir.mkdir(parents=True, exist_ok=True)
    evidence = {}
    atom_url = "https://github.com/apache/echarts-doc/commits/master.atom"
    atom, receipt = fetch(atom_url)
    if COMMIT.encode("ascii") not in atom:
        raise ValueError("Pinned commit is not present in the recorded master feed")
    (evidence_dir / "revision.atom").write_bytes(atom)
    save(evidence_dir / "revision.atom.receipt.json", receipt)
    evidence["revision.atom"] = receipt
    for name, path in (("repository-license.txt", "LICENSE"), ("repository-readme.md", "README.md")):
        data, receipt = fetch(f"{base_url}/{path}")
        dest = evidence_dir / name
        dest.write_bytes(data)
        save(dest.with_suffix(dest.suffix + ".receipt.json"), receipt)
        evidence[name] = receipt
    license_text = (evidence_dir / "repository-license.txt").read_text(encoding="utf-8-sig")
    readme = (evidence_dir / "repository-readme.md").read_text(encoding="utf-8-sig")
    if "Apache License" not in license_text or "Version 2.0" not in license_text:
        raise ValueError("Pinned repository license is not Apache-2.0")
    if "Apache ECharts Official Website" not in readme or "中文" not in readme or "Tutorial" not in readme or "doc markdown" not in readme.lower():
        raise ValueError("Pinned README does not establish official Chinese tutorial/document scope")
    save(output / "license-evidence-manifest-r1.json", {
        "kind": "apache_echarts_chinese_docs_license_evidence_r1",
        "status": "repository_apache_2_license_and_official_chinese_tutorial_scope_verified",
        "interpretation": "At the pinned revision, the root LICENSE grants Apache License 2.0 rights; README identifies this repository as part of the Apache ECharts official website, links Chinese tutorials, and describes Markdown document development. This batch is restricted to selected Chinese tutorial prose; exclude examples, assets, and third-party content.",
        "partition_sha256": digest(partition_path), "selection_sha256": digest(selection_path),
        "files": evidence, "bodies_downloaded_before_partition": False})

    downloaded = []
    raw_dir = output / "raw"
    for path in FILES:
        data, receipt = fetch(f"{base_url}/{path}")
        raw_path = raw_dir / path
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        raw_path.write_bytes(data)
        save(raw_path.with_suffix(raw_path.suffix + ".receipt.json"), receipt)
        downloaded.append({"repo": REPO, "commit": COMMIT, "path": path,
            "role": "validation_only", "source_group": REPO, "license": LICENSE,
            "title": path.rsplit("/", 1)[-1], "attribution": ATTRIBUTION,
            "origin": f"https://github.com/{REPO}/blob/{COMMIT}/{path}",
            "history_url": f"https://github.com/{REPO}/commits/{COMMIT}/{path}",
            "raw_path": str(raw_path.relative_to(output)), "raw_sha256": receipt["sha256"], "bytes": len(data)})

    base = project / "data/petlm/prepared-chinese-v26r1-strict"
    tokens = project / "data/petlm/tokens-chinese-v26r1-strict-24k"
    parent_meta = json.loads((base / "clean-index.meta.json").read_text(encoding="utf-8"))
    if checksum(base / "manifest.json") != parent_meta["snapshot_manifest_sha256"] or checksum(base / "clean-index.sqlite") != parent_meta["index_sha256"]:
        raise ValueError("Parent corpus/index integrity check failed")
    tokenizer_meta = json.loads((tokens / "manifest.json").read_text(encoding="utf-8"))
    if checksum(tokens / "tokenizer.model") != tokenizer_meta["tokenizer_sha256"]:
        raise ValueError("Tokenizer integrity check failed")
    tokenizer = spm.SentencePieceProcessor(model_proto=(tokens / "tokenizer.model").read_bytes())

    history_files = [p for p in cycle.rglob("review.json") if p != output / "review.json"]
    historical, history_rows = set(), 0
    for path in history_files:
        try:
            prior = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if "pending" in prior.get("status", ""):
            continue
        for old in prior.get("rows", []):
            if old.get("human_decision") in ("pass", "fail", "reject") and old.get("text"):
                historical.update(fingerprints(old["text"]))
                history_rows += 1

    db = sqlite3.connect((base / "clean-index.sqlite").resolve().as_uri() + "?mode=ro", uri=True)
    candidates, rejected = [], Counter()
    try:
        for doc in downloaded:
            source_text = (output / doc["raw_path"]).read_text(encoding="utf-8-sig")
            for index, block in enumerate(clean_blocks(source_text)):
                if not block.strip():
                    continue
                text = normalize(re.sub(r"\s+", " ", block.strip()))
                reason = quality_reason(text)
                if reason:
                    rejected[f"{reason}/{doc['path']}"] += 1
                    continue
                full, prefix = canonical_hashes(text)
                if db.execute("SELECT 1 FROM hashes WHERE full=? OR prefix=? LIMIT 1", (full, prefix)).fetchone():
                    rejected[f"parent_full_prefix/{doc['path']}"] += 1
                    continue
                if fingerprints(text) & historical:
                    rejected[f"historical_review_fingerprint/{doc['path']}"] += 1
                    continue
                encoded = tokenizer.encode(text)
                if tokenizer.unk_id() in encoded or compact(tokenizer.decode(encoded)) != compact(text):
                    rejected[f"tokenizer_roundtrip/{doc['path']}"] += 1
                    continue
                candidates.append({"id": full, "source": REPO, "source_group": REPO, "text": text,
                    "split": "validation", "split_group": REPO + ":" + doc["path"],
                    "source_path": doc["path"], "title": doc["title"], "origin": doc["origin"],
                    "history_url": doc["history_url"], "attribution": ATTRIBUTION,
                    "license": LICENSE, "license_url": LICENSE_URL, "commit": COMMIT,
                    "raw_sha256": doc["raw_sha256"], "block_index": index,
                    "tokens_with_eos": len(encoded) + 1, "human_review_status": "pending",
                    "human_decision": None, "reviewer": None, "training_eligible": False})
    finally:
        db.close()

    grouped, unique, seen = {}, [], set()
    for row in candidates:
        current = fingerprints(row["text"])
        if current & seen:
            rejected["candidate_fingerprint_duplicate"] += 1
            continue
        seen.update(current)
        grouped.setdefault(row["source_path"], []).append(row)
    while len(unique) < MAX_ROWS and any(grouped.values()):
        for path in FILES:
            if grouped.get(path) and len(unique) < MAX_ROWS:
                unique.append(grouped[path].pop(0))
    rows = unique
    review = {"status": "pending_human_review", "scope": "Only displayed sample rows are reviewable; unsampled candidates are not admitted.",
        "source_roles_fixed_before_sampling": True, "parent_full_prefix_check": "completed",
        "historical_review_fingerprint_check": "completed", "historical_review_files_checked": len(history_files),
        "historical_review_rows_checked": history_rows, "rows": rows}
    save(output / "review.json", review)
    lines = ["# Apache ECharts 中文教程独立验证候选审核批次 r1c", "",
        "用途仅限独立验证，不进入训练。固定 Apache ECharts 官方文档仓库提交；根目录 LICENSE 为 Apache-2.0，README 将其列为官方站点源码并列出中文教程。仅保留连续中文教程正文，排除代码、示例、链接、图片和第三方材料。",
        f"已对父模型全文/前缀索引和 {history_rows} 条已有明确审核结论的历史样本进行排重；展示候选仍须逐条审核。", ""]
    for i, row in enumerate(rows, 1):
        lines.extend([f"## ECHARTS-ZH-R1C-{i:03d} · 独立验证", f"文件：{row['source_path']}",
            f"来源：{row['origin']}", f"作者历史：{row['history_url']}",
            f"署名：{ATTRIBUTION}", f"许可：Apache-2.0 · {LICENSE_URL}", "", row["text"], "",
            "人工结论：待审核", "审核人：", "理由：", ""])
    (output / "review.md").write_text("\n".join(lines), encoding="utf-8")

    token_count = sum(int(row["tokens_with_eos"]) for row in rows)
    audit = {"status": "complete_no_matches" if not any("parent_full_prefix" in k or "historical_review_fingerprint" in k for k in rejected) else "completed_with_rejections",
        "historical_review_files_checked": len(history_files), "historical_review_rows_checked": history_rows,
        "candidate_rows_after_parent_and_history_dedup": len(candidates),
        "candidate_parent_overlap_rows_rejected": sum(v for k, v in rejected.items() if "parent_full_prefix" in k),
        "candidate_history_overlap_rows_rejected": sum(v for k, v in rejected.items() if "historical_review_fingerprint" in k)}
    save(output / "history-dedup-audit.json", audit)
    manifest = {"kind": "apache_echarts_chinese_docs_independent_validation_pilot_r1",
        "status": "pending_human_review", "source_partition_sha256": digest(partition_path),
        "source_selection_sha256": digest(selection_path),
        "license_evidence_sha256": checksum(output / "license-evidence-manifest-r1.json"),
        "parent_manifest_sha256": checksum(base / "manifest.json"), "tokenizer_sha256": tokenizer_meta["tokenizer_sha256"],
        "source": {"repo": REPO, "commit": COMMIT, "role": "validation_only", "license": LICENSE},
        "documents": downloaded, "review_rows": len(rows), "candidate_validation_tokens_with_eos": token_count,
        "history_dedup_audit": audit, "rejected": dict(rejected), "human_review_completed": False,
        "candidate_pool_admitted": False, "training_ready": False, "training_started": False, "sft_allowed": False,
        "limitations": ["Charts documentation is not natural daily dialogue.",
            "Candidate rows are not approved until individually reviewed.", "The sample is not a frozen blind benchmark."]}
    save(output / "manifest.json", manifest)

    relative = f"data/petlm/experiments/foundation-chinese-quality-cycle-r1/{BATCH}"
    readiness_path = cycle / "corpus-readiness-r1.json"
    readiness = json.loads(readiness_path.read_text(encoding="utf-8"))
    old_batch = "echarts-docs-validation-r1b"
    old_output = cycle / old_batch
    old_manifest_path = old_output / "manifest.json"
    if old_manifest_path.exists():
        old_manifest = json.loads(old_manifest_path.read_text(encoding="utf-8"))
        old_manifest.update(status="withdrawn_before_human_review_quality_screen_failure",
            withdrawal_reason="Initial sample included context-dependent passages, a trademark marking, and an obvious wording defect; excluded before human review.",
            candidate_pool_admitted=False, training_started=False)
        save(old_manifest_path, old_manifest)
        old_review_path = old_output / "review.json"
        if old_review_path.exists():
            old_review = json.loads(old_review_path.read_text(encoding="utf-8"))
            old_review.update(status="withdrawn_before_human_review", withdrawal_reason=old_manifest["withdrawal_reason"])
            for old_row in old_review.get("rows", []):
                old_row["human_review_status"] = "withdrawn"
                old_row["human_decision"] = "withdrawn"
            save(old_review_path, old_review)
        old_md = old_output / "review.md"
        if old_md.exists():
            prior_text = old_md.read_text(encoding="utf-8")
            prior_text = "本批已于人工审核前撤回：包含上下文依赖/措辞问题条目，请勿审核或纳入语料。\n\n" + prior_text.replace("人工结论：待审核", "人工结论：已撤回，不审核")
            old_md.write_text(prior_text, encoding="utf-8")
        old_pending = readiness.get("pending_candidate_pilots", {}).get(old_batch)
        if old_pending:
            old_pending["status"] = "withdrawn_before_human_review_quality_screen_failure"
            old_pending["approved_tokens"] = 0
    readiness.setdefault("pending_candidate_pilots", {})[BATCH] = {
        "path": f"{relative}/manifest.json", "review_path": f"{relative}/review.md",
        "source": REPO, "role": "validation_only", "rows": len(rows),
        "candidate_validation_tokens": token_count, "license": LICENSE,
        "status": "pending_human_review", "approved_tokens": 0, "training_started": False}
    readiness["updated_date"] = datetime.now(timezone.utc).date().isoformat()
    readiness["training_ready"] = False
    save(readiness_path, readiness)
    status_path = cycle / "cycle-status-r1.json"
    status = json.loads(status_path.read_text(encoding="utf-8"))
    status["status"] = "validation_candidate_pending_review_corpus_not_ready"
    status["foundation_training_allowed"] = False
    status["sft_allowed"] = False
    status.setdefault("candidate_pilots", {})[BATCH] = {
        "path": f"{relative}/manifest.json", "review_path": f"{relative}/review.md",
        "status": "pending_human_review", "training_source_groups": [],
        "independent_validation_source_groups": [REPO], "reviewed_rows": 0,
        "candidate_validation_rows": len(rows), "candidate_validation_tokens": token_count,
        "approved_train_rows": 0, "approved_train_tokens": 0,
        "approved_validation_rows": 0, "approved_validation_tokens": 0,
        "candidate_pool_admitted": False, "training_ready": False, "training_started": False}
    old_status = status.get("candidate_pilots", {}).get(old_batch)
    if old_status:
        old_status["status"] = "withdrawn_before_human_review_quality_screen_failure"
        old_status["approved_validation_rows"] = 0
        old_status["approved_validation_tokens"] = 0
        old_status["training_started"] = False
    status.setdefault("artifacts", {})[BATCH] = {"path": f"{relative}/manifest.json", "sha256": checksum(output / "manifest.json")}
    if old_batch in status.get("artifacts", {}):
        status["artifacts"][old_batch]["sha256"] = checksum(old_manifest_path)
    status["artifacts"]["corpus_readiness_audit"]["sha256"] = checksum(readiness_path)
    status["next_action"] = f"Review the {len(rows)} displayed Apache ECharts Chinese validation candidates in {relative}/review.md; candidates remain excluded from approved totals until individually accepted. Foundation training and SFT remain disabled."
    save(status_path, status)
    print(json.dumps({"status": manifest["status"], "review_path": str(output / "review.md"),
        "review_rows": len(rows), "candidate_validation_tokens_with_eos": token_count,
        "history_dedup_audit": audit, "rejected": dict(rejected), "approved_tokens_added": 0,
        "training_started": False}, ensure_ascii=False))


if __name__ == "__main__":
    main()
