"""Acquire a small, pinned Ant Design Chinese documentation validation pilot."""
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


REPO = "ant-design/ant-design"
COMMIT = "f95109b2665a76f7cfea41e22685de45980f18d8"
LICENSE = "MIT"
LICENSE_URL = "https://opensource.org/license/mit"
ATTRIBUTION = "Ant Design project and documentation contributors"
BATCH = "antdesign-docs-validation-r1"
FILES = ["docs/react/introduce.zh-CN.md", "docs/react/customize-theme.zh-CN.md", "docs/react/i18n.zh-CN.md"]
MAX_ROWS = 9


def quality_reason(text: str):
    if re.match(r"^(?:上面|下面|上述|这种|此前|前面|如下|如上)", text):
        return "context_dependent"
    if re.search(r"(?:TODO|FIXME|此处省略|点击这里|见下图|如下图)", text):
        return "incomplete_or_placeholder"
    if re.search(r"\bTM\b|™|®", text):
        return "trademark_marking"
    reason = base_quality_reason(text)
    if reason:
        return reason
    normalized = compact(text)
    if len(re.findall(r"[\u3400-\u9fff]", normalized)) / max(1, len(normalized)) < .70:
        return "low_chinese_ratio"
    if re.search(r"(?:的的|了了|。。|，，|,,|关系数据数据库|他们的数据)", text):
        return "obvious_wording_defect"
    return None


def main():
    project, ledger = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
    cycle = ledger / "data/petlm/experiments/foundation-chinese-quality-cycle-r1"
    output = cycle / BATCH
    if (output / "manifest.json").exists():
        raise FileExistsError(output)
    output.mkdir(parents=True, exist_ok=True)

    partition = {"kind": "ant_design_chinese_docs_validation_partition_r1",
        "status": "validation_role_fixed_before_text_download",
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "training_sources": [], "validation_sources": [REPO], "test_sources": [],
        "source_group_rule": "This pinned Ant Design Chinese documentation source group is validation-only and cannot be used for training.",
        "source": {"repo": REPO, "commit": COMMIT, "role": "validation_only", "license": LICENSE,
            "license_url": LICENSE_URL, "attribution": ATTRIBUTION, "files": FILES,
            "content_scope": "Original Chinese documentation prose only; code, examples, lists, links, assets, and third-party material excluded."},
        "training_started": False}
    partition_path = output / "source-partition-r1.json"
    save(partition_path, partition)
    selection = {"kind": "fixed_ant_design_chinese_validation_selection_r1",
        "fixed_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_partition_sha256": digest(partition_path),
        "documents": [{"repo": REPO, "commit": COMMIT, "path": path,
            "role": "validation_only", "source_group": REPO, "license": LICENSE} for path in FILES]}
    selection_path = output / "source-selection-r1.json"
    save(selection_path, selection)

    base_url = f"https://raw.githubusercontent.com/{REPO}/{COMMIT}"
    evidence_dir = output / "license-evidence"
    evidence_dir.mkdir(parents=True, exist_ok=True)
    evidence = {}
    atom_url = "https://github.com/ant-design/ant-design/commits/master.atom"
    atom, receipt = fetch(atom_url)
    if COMMIT.encode("ascii") not in atom:
        raise ValueError("Pinned commit is not present in the recorded master feed")
    (evidence_dir / "revision.atom").write_bytes(atom)
    save(evidence_dir / "revision.atom.receipt.json", receipt)
    evidence["revision.atom"] = receipt
    for name, path in (("repository-license.txt", "LICENSE"), ("repository-readme.md", "README.md"),
                       ("chinese-readme.md", "README-zh_CN.md")):
        data, receipt = fetch(f"{base_url}/{path}")
        dest = evidence_dir / name
        dest.write_bytes(data)
        save(dest.with_suffix(dest.suffix + ".receipt.json"), receipt)
        evidence[name] = receipt
    license_text = (evidence_dir / "repository-license.txt").read_text(encoding="utf-8-sig")
    readme = (evidence_dir / "repository-readme.md").read_text(encoding="utf-8-sig")
    chinese_readme = (evidence_dir / "chinese-readme.md").read_text(encoding="utf-8-sig")
    if "mit license" not in license_text.lower() or "permission is hereby granted" not in license_text.lower():
        raise ValueError("Pinned repository license is not MIT")
    if "An enterprise-class UI design language and React UI library" not in readme or "docs/react" not in readme:
        raise ValueError("Pinned README does not establish official product/documentation scope")
    if "Ant Design" not in chinese_readme or "中文" not in chinese_readme:
        raise ValueError("Pinned Chinese README identity could not be verified")
    save(output / "license-evidence-manifest-r1.json", {
        "kind": "ant_design_chinese_docs_license_evidence_r1",
        "status": "repository_mit_license_and_official_chinese_docs_scope_verified",
        "interpretation": "At the pinned revision, LICENSE grants MIT rights; the root README identifies Ant Design as an enterprise UI language/React UI library, links the Chinese README, and describes docs/react as project documentation. This batch is restricted to original Chinese docs; separately licensed content/assets and third-party material are excluded.",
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
        fm = re.match(r"\A---\s*\n(.*?)\n---\s*\n", data.decode("utf-8-sig"), flags=re.S)
        title_match = re.search(r"(?m)^title:\s*[\"']?(.*?)[\"']?\s*$", fm.group(1)) if fm else None
        downloaded.append({"repo": REPO, "commit": COMMIT, "path": path,
            "role": "validation_only", "source_group": REPO, "license": LICENSE,
            "title": title_match.group(1).strip() if title_match else path.rsplit("/", 1)[-1],
            "attribution": ATTRIBUTION,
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

    grouped, rows, seen = {}, [], set()
    for row in candidates:
        current = fingerprints(row["text"])
        if current & seen:
            rejected["candidate_fingerprint_duplicate"] += 1
            continue
        seen.update(current)
        grouped.setdefault(row["source_path"], []).append(row)
    while len(rows) < MAX_ROWS and any(grouped.values()):
        for path in FILES:
            if grouped.get(path) and len(rows) < MAX_ROWS:
                rows.append(grouped[path].pop(0))
    review = {"status": "pending_human_review", "scope": "Only displayed sample rows are reviewable; unsampled candidates are not admitted.",
        "source_roles_fixed_before_sampling": True, "parent_full_prefix_check": "completed",
        "historical_review_fingerprint_check": "completed", "historical_review_files_checked": len(history_files),
        "historical_review_rows_checked": history_rows, "rows": rows}
    save(output / "review.json", review)
    lines = ["# Ant Design 中文文档独立验证候选审核批次 r1", "",
        "用途仅限独立验证，不进入训练。固定 Ant Design 官方文档提交；根目录 LICENSE 为 MIT，README 指向项目中文说明和 docs/react 文档目录。只保留连续中文说明正文；代码、示例、链接、图片和第三方材料排除。",
        f"已对父模型全文/前缀索引和 {history_rows} 条已有明确审核结论的历史样本进行排重；展示候选仍须逐条审核。", ""]
    for i, row in enumerate(rows, 1):
        lines.extend([f"## ANT-ZH-R1-{i:03d} · 独立验证", f"文件：{row['source_path']}",
            f"标题：{row['title']}", f"来源：{row['origin']}", f"作者历史：{row['history_url']}",
            f"署名：{ATTRIBUTION}", f"许可：MIT · {LICENSE_URL}", "", row["text"], "",
            "人工结论：待审核", "审核人：", "理由：", ""])
    (output / "review.md").write_text("\n".join(lines), encoding="utf-8")

    token_count = sum(int(row["tokens_with_eos"]) for row in rows)
    audit = {"status": "complete_no_matches" if not any("parent_full_prefix" in k or "historical_review_fingerprint" in k for k in rejected) else "completed_with_rejections",
        "historical_review_files_checked": len(history_files), "historical_review_rows_checked": history_rows,
        "candidate_rows_after_parent_and_history_dedup": len(candidates),
        "candidate_parent_overlap_rows_rejected": sum(v for k, v in rejected.items() if "parent_full_prefix" in k),
        "candidate_history_overlap_rows_rejected": sum(v for k, v in rejected.items() if "historical_review_fingerprint" in k)}
    save(output / "history-dedup-audit.json", audit)
    manifest = {"kind": "ant_design_chinese_docs_independent_validation_pilot_r1",
        "status": "pending_human_review", "source_partition_sha256": digest(partition_path),
        "source_selection_sha256": digest(selection_path),
        "license_evidence_sha256": checksum(output / "license-evidence-manifest-r1.json"),
        "parent_manifest_sha256": checksum(base / "manifest.json"), "tokenizer_sha256": tokenizer_meta["tokenizer_sha256"],
        "source": {"repo": REPO, "commit": COMMIT, "role": "validation_only", "license": LICENSE},
        "documents": downloaded, "review_rows": len(rows), "candidate_validation_tokens_with_eos": token_count,
        "history_dedup_audit": audit, "rejected": dict(rejected), "human_review_completed": False,
        "candidate_pool_admitted": False, "training_ready": False, "training_started": False, "sft_allowed": False,
        "limitations": ["Product documentation is not natural daily dialogue.",
            "Candidate rows are not approved until individually reviewed.", "The sample is not a frozen blind benchmark."]}
    save(output / "manifest.json", manifest)

    relative = f"data/petlm/experiments/foundation-chinese-quality-cycle-r1/{BATCH}"
    readiness_path = cycle / "corpus-readiness-r1.json"
    readiness = json.loads(readiness_path.read_text(encoding="utf-8"))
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
    status.setdefault("artifacts", {})[BATCH] = {"path": f"{relative}/manifest.json", "sha256": checksum(output / "manifest.json")}
    status["artifacts"]["corpus_readiness_audit"]["sha256"] = checksum(readiness_path)
    status["next_action"] = f"Review the {len(rows)} displayed Ant Design Chinese validation candidates in {relative}/review.md; candidates remain excluded from approved totals until individually accepted. Foundation training and SFT remain disabled."
    save(status_path, status)
    print(json.dumps({"status": manifest["status"], "review_path": str(output / "review.md"),
        "review_rows": len(rows), "candidate_validation_tokens_with_eos": token_count,
        "history_dedup_audit": audit, "rejected": dict(rejected), "approved_tokens_added": 0,
        "training_started": False}, ensure_ascii=False))


if __name__ == "__main__":
    main()
