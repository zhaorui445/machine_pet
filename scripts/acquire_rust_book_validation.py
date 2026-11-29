"""Acquire a pinned Rust Chinese book validation pilot."""
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sqlite3
import sys
import time
from urllib.request import Request, urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import sentencepiece as spm
from petlm.foundation_diagnostics import compact
from petlm.pretrain_increment import canonical_hashes
from petlm.run import checksum
from petlm.wikimedia_prose import fingerprints, normalize
from acquire_dubbo_docs_validation import sha, digest, save, clean_blocks, quality_reason as base_quality_reason

REPO = "KaiserY/trpl-zh-cn"
COMMIT = "956996e0e8803f3b4a0d65d553acb1f9f9a0eafc"
LICENSE = "MIT"
LICENSE_URL = "https://opensource.org/license/mit/"
ATTRIBUTION = "KaiserY/trpl-zh-cn and Rust 中文社区 translation contributors; upstream Rust Project contributors"
BATCH = "rust-book-zh-validation-r1e"
FILES = [
    "src/ch03-01-variables-and-mutability.md",
    "src/ch03-02-data-types.md",
    "src/ch04-01-what-is-ownership.md",
]
MAX_ROWS = 9


def fetch(url):
    last_error = None
    for attempt in range(3):
        try:
            request = Request(url, headers={"User-Agent": "PetLMResearch/1.0 (pinned Rust Chinese book screening)"})
            with urlopen(request, timeout=60) as response:
                data = response.read()
                receipt = {"url": url, "final_url": response.geturl(), "http_status": response.status,
                           "retrieved_at_utc": datetime.now(timezone.utc).isoformat(), "bytes": len(data),
                           "sha256": sha(data), "attempt": attempt + 1}
            if receipt["http_status"] != 200:
                raise ValueError(f"Unexpected HTTP status for {url}: {receipt['http_status']}")
            return data, receipt
        except Exception as error:
            last_error = error
            if attempt < 2:
                time.sleep(2 ** attempt)
    raise last_error


def title_of(markdown):
    frontmatter = re.match(r"\A---\s*\n(.*?)\n---\s*\n", markdown, flags=re.S)
    title = re.search(r"(?m)^title:\s*[\"']?(.*?)[\"']?\s*$", frontmatter.group(1)) if frontmatter else None
    return title.group(1).strip() if title else None


def quality_reason(text):
    if re.match(r"^(?:上面|下面|上述|这种|此前|前面|如下|如上|本节|本章|这一页|这是一页|这里)", text):
        return "context_dependent"
    if re.search(r"上述|请参阅|参考.{0,8}(?:章节|文档)|见下图|如下图|上图|下图|读这里|阅读本页|TODO|FIXME|第[一二三四五六七八九十\d]+章|第[一二三四五六七八九十\d]+节|本章|本节|这个例子|该例子|另一个包含多个值|表格\s*\d|表\s*\d|那么该使用哪种|之后我们|接下来|编译并没有产生任何错误", text, flags=re.I):
        return "context_dependent_or_placeholder"
    reason = base_quality_reason(text)
    if reason:
        return reason
    normalized = compact(text)
    if len(re.findall(r"[\u3400-\u9fff]", normalized)) / max(1, len(normalized)) < 0.68:
        return "low_chinese_ratio"
    if re.search(r"(?:的的|了了|。。|，，|,,|关系数据数据库|他们的数据)", text):
        return "obvious_wording_defect"
    return None


def main():
    project = Path(sys.argv[1]).resolve()
    ledger = Path(sys.argv[2]).resolve()
    cycle = ledger / "data/petlm/experiments/foundation-chinese-quality-cycle-r1"
    output = cycle / BATCH
    if (output / "manifest.json").exists():
        raise FileExistsError(output)
    output.mkdir(parents=True, exist_ok=True)

    partition = {
        "kind": "rust_chinese_book_validation_partition_r1",
        "status": "validation_role_fixed_before_text_download",
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "training_sources": [], "validation_sources": [REPO], "test_sources": [],
        "source_group_rule": "This pinned Rust Chinese translation repository and chapter group is validation-only and cannot be used for training.",
        "source": {"repo": REPO, "commit": COMMIT, "role": "validation_only", "license": LICENSE,
                   "license_url": LICENSE_URL, "attribution": ATTRIBUTION, "files": FILES,
                   "content_scope": "Chinese educational translation prose only; code examples, links, images, tables, and unrelated materials excluded."},
        "training_started": False,
    }
    partition_path = output / "source-partition-r1.json"
    save(partition_path, partition)
    selection = {
        "kind": "fixed_rust_chinese_book_validation_selection_r1",
        "fixed_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_partition_sha256": digest(partition_path),
        "documents": [{"repo": REPO, "commit": COMMIT, "path": path, "role": "validation_only",
                       "source_group": REPO, "license": LICENSE} for path in FILES],
    }
    selection_path = output / "source-selection-r1.json"
    save(selection_path, selection)

    base_url = f"https://raw.githubusercontent.com/{REPO}/{COMMIT}"
    evidence_dir = output / "license-evidence"
    evidence_dir.mkdir(exist_ok=True)
    evidence = {}
    for name, path in (("repository-license.txt", "LICENSE"), ("repository-readme.md", "README.md")):
        data, receipt = fetch(f"{base_url}/{path}")
        destination = evidence_dir / name
        destination.write_bytes(data)
        save(destination.with_suffix(destination.suffix + ".receipt.json"), receipt)
        evidence[name] = receipt
    license_text = (evidence_dir / "repository-license.txt").read_text(encoding="utf-8-sig")
    readme = (evidence_dir / "repository-readme.md").read_text(encoding="utf-8-sig")
    if "MIT License" not in license_text or "Rust 程序设计语言" not in readme or "简体中文版" not in readme:
        raise ValueError("Repository license or official project scope could not be verified")

    documents = []
    selected_receipts = {}
    raw_dir = output / "raw"
    for path in FILES:
        data, receipt = fetch(f"{base_url}/{path}")
        raw_path = raw_dir / path
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        raw_path.write_bytes(data)
        save(raw_path.with_suffix(raw_path.suffix + ".receipt.json"), receipt)
        body = data.decode("utf-8-sig")
        if re.search(r"(?:CC-BY|CC BY|Creative Commons|All Rights Reserved|保留所有权利)", body, flags=re.I):
            raise ValueError(f"Selected document contains a potentially conflicting license notice: {path}")
        upstream_match = re.search(r"\[[^\]]+\]\((https://github\.com/rust-lang/book/blob/[^)]+)\)", body)
        upstream_commit_match = re.search(r"(?m)^>\s*commit\s+([0-9a-f]{40})\s*$", body)
        if not upstream_match or not upstream_commit_match:
            raise ValueError(f"Chapter does not provide an upstream source and commit: {path}")
        selected_receipts[path] = receipt
        documents.append({"repo": REPO, "commit": COMMIT, "path": path, "role": "validation_only",
                          "source_group": REPO, "license": LICENSE, "title": title_of(body) or Path(path).stem,
                          "attribution": ATTRIBUTION, "origin": f"https://github.com/{REPO}/blob/{COMMIT}/{path}",
                          "history_url": f"https://github.com/{REPO}/commits/{COMMIT}/{path}",
                          "upstream_origin": upstream_match.group(1), "upstream_commit": upstream_commit_match.group(1),
                          "raw_path": str(raw_path.relative_to(output)), "raw_sha256": receipt["sha256"],
                          "bytes": len(data)})
    save(output / "license-evidence-manifest-r1.json", {
        "kind": "rust_chinese_book_license_evidence_r1",
        "status": "repository_mit_license_and_translation_scope_verified",
        "interpretation": "The pinned KaiserY/trpl-zh-cn repository LICENSE is MIT. Its README identifies the repository as the Simplified Chinese translation of The Rust Programming Language and points each chapter to the corresponding upstream chapter and commit. Preserve translation-community and upstream-book attribution; exclude code examples and unrelated assets.",
        "partition_sha256": digest(partition_path), "selection_sha256": digest(selection_path),
        "files": evidence, "selected_document_receipts": selected_receipts,
        "selected_documents_with_conflicting_license_notice": [],
        "bodies_downloaded_before_partition": False,
    })

    base = project / "data/petlm/prepared-chinese-v26r1-strict"
    token_dir = project / "data/petlm/tokens-chinese-v26r1-strict-24k"
    parent_meta = json.loads((base / "clean-index.meta.json").read_text(encoding="utf-8"))
    token_meta = json.loads((token_dir / "manifest.json").read_text(encoding="utf-8"))
    if (checksum(base / "manifest.json") != parent_meta["snapshot_manifest_sha256"] or
            checksum(base / "clean-index.sqlite") != parent_meta["index_sha256"] or
            checksum(token_dir / "tokenizer.model") != token_meta["tokenizer_sha256"]):
        raise ValueError("Parent corpus, index, or tokenizer integrity check failed")
    tokenizer = spm.SentencePieceProcessor(model_proto=(token_dir / "tokenizer.model").read_bytes())

    history_files = [path for path in cycle.rglob("review.json") if path != output / "review.json"]
    historical, historical_rows = set(), 0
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
                historical_rows += 1

    database = sqlite3.connect((base / "clean-index.sqlite").resolve().as_uri() + "?mode=ro", uri=True)
    candidates, rejected = [], Counter()
    try:
        for document in documents:
            markdown = (output / document["raw_path"]).read_text(encoding="utf-8-sig")
            for block_index, block in enumerate(clean_blocks(markdown)):
                if not block.strip():
                    continue
                text = normalize(re.sub(r"\s+", " ", block.strip()))
                text = re.sub(r"(?<=[\u3400-\u9fff])\s+(?=[\u3400-\u9fff])", "", text)
                text = re.sub(r"(?<=[，。！？,])\s+(?=[\u3400-\u9fff])", "", text)
                reason = quality_reason(text)
                if reason:
                    rejected[f"{reason}/{document['path']}"] += 1
                    continue
                full_hash, prefix_hash = canonical_hashes(text)
                if database.execute("SELECT 1 FROM hashes WHERE full=? OR prefix=? LIMIT 1", (full_hash, prefix_hash)).fetchone():
                    rejected[f"parent_full_prefix/{document['path']}"] += 1
                    continue
                if fingerprints(text) & historical:
                    rejected[f"historical_review_fingerprint/{document['path']}"] += 1
                    continue
                encoded = tokenizer.encode(text)
                if tokenizer.unk_id() in encoded or compact(tokenizer.decode(encoded)) != compact(text):
                    rejected[f"tokenizer_roundtrip/{document['path']}"] += 1
                    continue
                candidates.append({"id": full_hash, "source": REPO, "source_group": REPO, "text": text,
                                   "split": "validation", "split_group": f"{REPO}:{document['path']}",
                                   "source_path": document["path"], "title": document["title"],
                                   "origin": document["origin"], "history_url": document["history_url"],
                                   "upstream_origin": document["upstream_origin"],
                                   "upstream_commit": document["upstream_commit"],
                                   "attribution": ATTRIBUTION, "license": LICENSE, "license_url": LICENSE_URL,
                                   "commit": COMMIT, "raw_sha256": document["raw_sha256"],
                                   "block_index": block_index, "tokens_with_eos": len(encoded) + 1,
                                   "human_review_status": "pending", "human_decision": None,
                                   "reviewer": None, "training_eligible": False})
    finally:
        database.close()

    grouped, seen = {}, set()
    for row in candidates:
        current = fingerprints(row["text"])
        if current & seen:
            rejected["candidate_fingerprint_duplicate"] += 1
            continue
        seen.update(current)
        grouped.setdefault(row["source_path"], []).append(row)
    rows = []
    while len(rows) < MAX_ROWS and any(grouped.values()):
        for path in FILES:
            if grouped.get(path) and len(rows) < MAX_ROWS:
                rows.append(grouped[path].pop(0))

    review = {"status": "pending_human_review",
              "scope": "Only displayed sample rows are reviewable; unsampled candidates are not admitted.",
              "source_roles_fixed_before_sampling": True, "parent_full_prefix_check": "completed",
              "historical_review_fingerprint_check": "completed",
              "historical_review_files_checked": len(history_files),
              "historical_review_rows_checked": historical_rows, "rows": rows}
    save(output / "review.json", review)
    lines = ["# Rust 中文教材独立验证候选审核批次 r1e", "",
             "用途仅限独立验证，不进入训练。固定 KaiserY/trpl-zh-cn 中文译本提交；仓库 LICENSE 为 MIT，README 明确该项目是《Rust 程序设计语言》的简体中文译本。只保留独立说明正文，排除代码示例、链接、图片、表格和无关材料。",
             f"已对父模型全文/前缀索引和 {historical_rows} 条已有明确审核结论的历史样本进行排重；展示候选仍须逐条审核。", ""]
    for index, row in enumerate(rows, 1):
        lines += [f"## RUSTBOOK-ZH-R1E-{index:03d} · 独立验证", f"文件：{row['source_path']}",
                  f"标题：{row['title']}", f"来源：{row['origin']}", f"作者历史：{row['history_url']}",
                  f"上游原章：{row['upstream_origin']}（提交 {row['upstream_commit']}）",
                  f"署名：{ATTRIBUTION}", f"许可：{LICENSE} · {LICENSE_URL}", "", row["text"], "",
                  "人工结论：待审核", "审核人：", "理由：", ""]
    (output / "review.md").write_text("\n".join(lines), encoding="utf-8")

    token_count = sum(row["tokens_with_eos"] for row in rows)
    audit = {"status": "complete_no_matches" if not any("parent_full_prefix" in key or "historical_review_fingerprint" in key for key in rejected) else "completed_with_rejections",
             "historical_review_files_checked": len(history_files), "historical_review_rows_checked": historical_rows,
             "candidate_rows_after_parent_and_history_dedup": len(candidates),
             "candidate_parent_overlap_rows_rejected": sum(value for key, value in rejected.items() if "parent_full_prefix" in key),
             "candidate_history_overlap_rows_rejected": sum(value for key, value in rejected.items() if "historical_review_fingerprint" in key)}
    save(output / "history-dedup-audit.json", audit)
    manifest = {"kind": "rust_chinese_book_independent_validation_pilot_r1",
                "status": "pending_human_review", "source_partition_sha256": digest(partition_path),
                "source_selection_sha256": digest(selection_path),
                "license_evidence_sha256": checksum(output / "license-evidence-manifest-r1.json"),
                "parent_manifest_sha256": checksum(base / "manifest.json"),
                "tokenizer_sha256": token_meta["tokenizer_sha256"],
                "source": {"repo": REPO, "commit": COMMIT, "role": "validation_only", "license": LICENSE},
                "documents": documents, "review_rows": len(rows), "candidate_validation_tokens_with_eos": token_count,
                "history_dedup_audit": audit, "rejected": dict(rejected), "human_review_completed": False,
                "candidate_pool_admitted": False, "training_ready": False, "training_started": False,
                "sft_allowed": False, "limitations": ["Technical documentation is not natural daily dialogue.",
                "Candidate rows are not approved until individually reviewed.", "The sample is not a frozen blind benchmark."]}
    save(output / "manifest.json", manifest)

    relative = f"data/petlm/experiments/foundation-chinese-quality-cycle-r1/{BATCH}"
    readiness_path = cycle / "corpus-readiness-r1.json"
    readiness = json.loads(readiness_path.read_text(encoding="utf-8"))
    readiness.setdefault("pending_candidate_pilots", {})[BATCH] = {
        "path": f"{relative}/manifest.json", "review_path": f"{relative}/review.md", "source": REPO,
        "role": "validation_only", "rows": len(rows), "candidate_validation_tokens": token_count,
        "license": LICENSE, "status": "pending_human_review", "approved_tokens": 0, "training_started": False}
    readiness["updated_date"] = datetime.now(timezone.utc).date().isoformat()
    readiness["training_ready"] = False
    save(readiness_path, readiness)
    status_path = cycle / "cycle-status-r1.json"
    status = json.loads(status_path.read_text(encoding="utf-8"))
    status.update(status="validation_candidate_pending_review_corpus_not_ready",
                  foundation_training_allowed=False, sft_allowed=False)
    status.setdefault("candidate_pilots", {})[BATCH] = {
        "path": f"{relative}/manifest.json", "review_path": f"{relative}/review.md",
        "status": "pending_human_review", "training_source_groups": [],
        "independent_validation_source_groups": [REPO], "reviewed_rows": 0,
        "candidate_validation_rows": len(rows), "candidate_validation_tokens": token_count,
        "approved_train_rows": 0, "approved_train_tokens": 0, "approved_validation_rows": 0,
        "approved_validation_tokens": 0, "candidate_pool_admitted": False,
        "training_ready": False, "training_started": False}
    status.setdefault("artifacts", {})[BATCH] = {"path": f"{relative}/manifest.json",
                                                  "sha256": checksum(output / "manifest.json")}
    status["artifacts"]["corpus_readiness_audit"]["sha256"] = checksum(readiness_path)
    status["next_action"] = f"Review the {len(rows)} displayed Rust Chinese book validation candidates in {relative}/review.md; candidates remain excluded from approved totals until individually accepted. Foundation training and SFT remain disabled."
    save(status_path, status)
    print(json.dumps({"status": "pending_human_review", "review_path": str(output / "review.md"),
                      "review_rows": len(rows), "candidate_validation_tokens_with_eos": token_count,
                      "history_dedup_audit": audit, "rejected": dict(rejected),
                      "approved_tokens_added": 0, "training_started": False}, ensure_ascii=False))


if __name__ == "__main__":
    main()
