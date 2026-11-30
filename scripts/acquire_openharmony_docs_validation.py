"""Acquire a small, pinned OpenHarmony Chinese documentation validation pilot."""
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import sys
from urllib.request import Request, urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import sentencepiece as spm
from petlm.foundation_diagnostics import compact
from petlm.pretrain_increment import canonical_hashes, PHONE, EMAIL, CN_ID, CARD, PRIVATE_DETAIL
from petlm.run import checksum
from petlm.wikimedia_prose import fingerprints, normalize


REPO = "openharmony/docs"
COMMIT = "f41b9345badd47c7ab0c263344cd7f4b5a549afb"
LICENSE = "CC-BY-4.0"
LICENSE_URL = "https://creativecommons.org/licenses/by/4.0/"
FILES = [
    "zh-cn/application-dev/quick-start/arkts-get-started.md",
    "zh-cn/application-dev/quick-start/app-clone.md",
]
MAX_ROWS = 12
STRUCTURE = re.compile(r"^\s*(?:#{1,6}\s|[-*+]\s|\d+[.)]\s|>|\||```|~~~)|!\[|https?://|www\.|\[[^\]]+\]\(", re.M)
CODELIKE = re.compile(r"</?[A-Za-z][^>]*>|\{\s*\}|\b(?:function\s*\(|const\s+\w+\s*=|let\s+\w+\s*=|return\s+|@ohos\.)")
CONTENT = re.compile(r"自杀|自残|自伤|处方|服药|诊断|感染|癌症|赌博|博彩|枪支|弹药|爆炸物|色情")
END = re.compile(r"[。！？!?][”’」』）)\"]*$")
CONTEXT = re.compile(r"(?:如图|如表|下图|上图|下表|上表|以下|下面|上面|上述|如下).{0,12}(?:所示|例子|内容|步骤|配置|代码|命令|表格)|请参阅|参见(?:上|下)文|在本节中|本章将|示例代码|主要特性及标准.*差异包括|关系如下|配置如下")


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def save(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def fetch(url: str):
    req = Request(url, headers={"User-Agent": "PetLMResearch/1.0 (pinned OpenHarmony Chinese docs screening)"})
    with urlopen(req, timeout=60) as response:
        data = response.read()
        receipt = {"url": url, "final_url": response.geturl(), "http_status": response.status,
                   "retrieved_at_utc": datetime.now(timezone.utc).isoformat(), "bytes": len(data), "sha256": sha(data)}
    if receipt["http_status"] != 200:
        raise ValueError(f"Unexpected HTTP status for {url}: {receipt['http_status']}")
    return data, receipt


def split_frontmatter(markdown: str):
    match = re.match(r"\A---\s*\n(.*?)\n---\s*\n", markdown, flags=re.S)
    if not match:
        return {}, markdown
    fm = match.group(1)
    title_match = re.search(r"(?m)^title:\s*[\"']?(.*?)[\"']?\s*$", fm)
    return {"title": title_match.group(1).strip() if title_match else None}, markdown[match.end():]


def clean_blocks(markdown: str):
    metadata, body = split_frontmatter(markdown)
    body = re.sub(r"<!--.*?-->", " ", body, flags=re.S)
    body = re.sub(r"```.*?```|~~~.*?~~~", " ", body, flags=re.S)
    body = re.sub(r"(?is)<table\b.*?</table>", " ", body)
    body = re.sub(r"(?m)^\s*\|.*(?:\n|$)", " ", body)
    body = re.sub(r"!\[([^\]]*)\]\([^)]*\)", " ", body)
    body = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", body)
    body = re.sub(r"\[([^\]]+)\]\[[^\]]*\]", r"\1", body)
    body = re.sub(r"\{\{.*?\}\}", " ", body, flags=re.S)
    body = re.sub(r"<[^>]+>", " ", body)
    body = re.sub(r"(?=^\s*(?:[-*+]\s+|\d+[.)]\s+))", "\n\n", body, flags=re.M)
    body = re.sub(r"(?m)^\s*#{1,6}\s+", "", body)
    body = re.sub(r"(?m)^\s*[-*+]\s+", "", body)
    body = re.sub(r"(?m)^\s*\d+[.)]\s+", "", body)
    body = re.sub(r"`([^`]*)`", r"\1", body)
    body = re.sub(r"\*\*(.*?)\*\*|__(.*?)__", lambda m: m.group(1) or m.group(2), body)
    body = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"\1", body)
    return metadata, re.split(r"\n\s*\n+", body)


def quality_reason(text: str):
    if not 70 <= len(text) <= 1500:
        return "length"
    if STRUCTURE.search(text) or "\ufffd" in text:
        return "markup_or_link"
    if re.search(r"\[[^\]]+\]|https?://|<[^>]*>|\{\s*\}", text) or CODELIKE.search(text):
        return "code_or_markup"
    if CONTEXT.search(text):
        return "context_dependent"
    if CONTENT.search(text) or any(p.search(text) for p in (PHONE, EMAIL, CN_ID, CARD, PRIVATE_DETAIL)):
        return "privacy_or_out_of_scope"
    normalized = compact(text)
    if len(re.findall(r"[\u3400-\u9fff]", normalized)) / max(1, len(normalized)) < .62:
        return "low_chinese_ratio"
    if len(re.findall(r"[。！？!?]", text)) < 1 or not END.search(text):
        return "incomplete_sentences"
    if re.search(r"(?:的的|了了|。。|，，|,,|\.\.)", text):
        return "obvious_text_defect"
    if re.search(r"(?:中的|由于|假设)\s*[,，。)]|假设\s+已|\(\s*\)", text):
        return "removed_example_left_sentence_incomplete"
    return None


def main():
    project = Path(sys.argv[1]).resolve()
    output = project / "data/petlm/experiments/foundation-chinese-quality-cycle-r1/openharmony-docs-validation-r1d"
    if (output / "manifest.json").exists():
        raise FileExistsError(output)
    output.mkdir(parents=True, exist_ok=True)

    partition = {
        "kind": "openharmony_chinese_docs_validation_partition_r1",
        "status": "validation_role_fixed_before_text_download",
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "training_sources": [], "validation_sources": [REPO], "test_sources": [],
        "source_group_rule": "This OpenHarmony Chinese documentation source group is validation-only and cannot be used for training.",
        "source": {"repo": REPO, "commit": COMMIT, "role": "validation_only",
                   "license": LICENSE, "license_url": LICENSE_URL,
                   "files": FILES,
                   "content_scope": "Original Chinese prose only; code examples, images, tables, links, and third-party material excluded."},
        "training_started": False,
    }
    partition_path = output / "source-partition-r1.json"
    save(partition_path, partition)
    selection = {"kind": "fixed_openharmony_validation_document_selection_r1",
                 "fixed_at_utc": datetime.now(timezone.utc).isoformat(),
                 "source_partition_sha256": digest(partition_path),
                 "documents": [{"repo": REPO, "commit": COMMIT, "path": path,
                                "role": "validation_only", "source_group": REPO,
                                "license": LICENSE} for path in FILES]}
    selection_path = output / "source-selection-r1.json"
    save(selection_path, selection)

    evidence_dir = output / "license-evidence"
    evidence = {}
    base_url = f"https://raw.githubusercontent.com/{REPO}/{COMMIT}"
    for name, path in (("license.txt", "LICENSE"), ("repository-readme.md", "README.md"),
                       ("chinese-legal-notices.md", "zh-cn/Legal-Notices.md"),
                       ("chinese-readme.md", "zh-cn/readme.md")):
        data, receipt = fetch(f"{base_url}/{path}")
        dest = evidence_dir / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        save(dest.with_suffix(dest.suffix + ".receipt.json"), receipt)
        evidence[name] = receipt
    license_text = (evidence_dir / "license.txt").read_text(encoding="utf-8")
    repo_readme = (evidence_dir / "repository-readme.md").read_text(encoding="utf-8")
    legal = (evidence_dir / "chinese-legal-notices.md").read_text(encoding="utf-8")
    zh_readme = (evidence_dir / "chinese-readme.md").read_text(encoding="utf-8")
    if "Attribution 4.0 International" not in license_text:
        raise ValueError("Repository license is not CC BY 4.0")
    if "OpenHarmony documentation repository" not in repo_readme or "OpenHarmony文档" not in legal or "CC BY 4.0" not in legal or "中文目录" not in zh_readme:
        raise ValueError("OpenHarmony documentation scope or Chinese text license could not be verified")
    save(output / "license-evidence-manifest-r1.json", {
        "kind": "openharmony_chinese_docs_text_license_evidence_r1",
        "status": "chinese_documentation_explicitly_cc_by_4_0_verified",
        "interpretation": "The pinned Chinese Legal-Notices file explicitly states OpenHarmony documentation is licensed under CC BY 4.0; the pinned root README identifies this as the OpenHarmony documentation repository and the Chinese README identifies the Chinese documentation directory. Preserve attribution and license URL; exclude separately licensed assets and third-party materials.",
        "partition_sha256": digest(partition_path), "selection_sha256": digest(selection_path),
        "files": evidence, "bodies_downloaded_before_partition": False,
    })

    downloaded = []
    raw_dir = output / "raw"
    for doc in selection["documents"]:
        data, receipt = fetch(f"{base_url}/{doc['path']}")
        path = raw_dir / doc["path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        save(path.with_suffix(path.suffix + ".receipt.json"), receipt)
        metadata, _ = split_frontmatter(data.decode("utf-8"))
        downloaded.append({**doc, "title": metadata.get("title"),
                           "attribution": "OpenHarmony Project documentation contributors",
                           "origin": f"https://github.com/{REPO}/blob/{COMMIT}/{doc['path']}",
                           "history_url": f"https://github.com/{REPO}/commits/{COMMIT}/{doc['path']}",
                           "raw_path": str(path.relative_to(output)), "raw_sha256": receipt["sha256"],
                           "bytes": len(data)})

    base = project / "data/petlm/prepared-chinese-v26r1-strict"
    tokens = project / "data/petlm/tokens-chinese-v26r1-strict-24k"
    parent_meta = json.loads((base / "clean-index.meta.json").read_text(encoding="utf-8"))
    if checksum(base / "manifest.json") != parent_meta["snapshot_manifest_sha256"] or checksum(base / "clean-index.sqlite") != parent_meta["index_sha256"]:
        raise ValueError("Parent corpus/index integrity check failed")
    tokenizer_meta = json.loads((tokens / "manifest.json").read_text(encoding="utf-8"))
    if checksum(tokens / "tokenizer.model") != tokenizer_meta["tokenizer_sha256"]:
        raise ValueError("Tokenizer integrity check failed")
    tokenizer = spm.SentencePieceProcessor(model_proto=(tokens / "tokenizer.model").read_bytes())

    cycle = project / "data/petlm/experiments/foundation-chinese-quality-cycle-r1"
    history_files = [path for path in cycle.rglob("review.json") if path != output / "review.json"]
    historical, history_rows = set(), 0
    for path in history_files:
        try:
            prior_review = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if "pending" in prior_review.get("status", ""):
            continue
        for prior in prior_review.get("rows", []):
            if prior.get("human_decision") in ("pass", "fail", "reject") and prior.get("text"):
                historical.update(fingerprints(prior["text"]))
                history_rows += 1

    db = sqlite3.connect((base / "clean-index.sqlite").resolve().as_uri() + "?mode=ro", uri=True)
    candidates, rejected = [], Counter()
    try:
        for doc in downloaded:
            source_text = (output / doc["raw_path"]).read_text(encoding="utf-8")
            metadata, blocks = clean_blocks(source_text)
            for index, block in enumerate(blocks):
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
                    "source_path": doc["path"], "title": doc.get("title"),
                    "origin": doc["origin"], "history_url": doc["history_url"],
                    "attribution": doc["attribution"], "license": LICENSE, "license_url": LICENSE_URL,
                    "commit": COMMIT, "raw_sha256": doc["raw_sha256"], "block_index": index,
                    "tokens_with_eos": len(encoded) + 1, "human_review_status": "pending",
                    "human_decision": None, "reviewer": None, "training_eligible": False})
    finally:
        db.close()

    unique, seen = [], set()
    for row in candidates:
        current = fingerprints(row["text"])
        if current & seen:
            rejected["candidate_fingerprint_duplicate"] += 1
            continue
        seen.update(current)
        unique.append(row)
    rows = unique[:MAX_ROWS]
    review = {"status": "pending_human_review",
              "scope": "Only displayed sample rows are reviewable; unsampled candidates are not admitted.",
              "source_roles_fixed_before_sampling": True, "parent_full_prefix_check": "completed",
              "historical_review_fingerprint_check": "completed",
              "historical_review_files_checked": len(history_files),
              "historical_review_rows_checked": history_rows, "rows": rows}
    save(output / "review.json", review)
    lines = ["# OpenHarmony 中文文档独立验证候选审核批次 r1", "",
        "用途仅限独立验证，不进入训练。固定 OpenHarmony 官方中文文档提交；中文 Legal-Notices 明确说明 OpenHarmony 文档采用 CC BY 4.0。保留项目署名与许可链接；代码、图片、表格、链接和第三方内容排除。", 
        f"已对父模型全文/前缀索引和 {history_rows} 条已有明确审核结论的历史样本进行排重；展示条目仍需逐条审核。", ""]
    for i, row in enumerate(rows, 1):
        lines.extend([f"## OH-ZH-R1-{i:03d} · 独立验证", f"文件：{row['source_path']}",
            f"标题：{row.get('title') or '未标注'}", f"来源：{row['origin']}",
            f"作者历史：{row['history_url']}", f"署名：{row['attribution']}",
            f"许可：{LICENSE} · {LICENSE_URL}", "", row["text"], "",
            "人工结论：待审核", "审核人：", "理由：", ""])
    (output / "review.md").write_text("\n".join(lines), encoding="utf-8")

    token_count = sum(int(row["tokens_with_eos"]) for row in rows)
    audit = {"status": "complete_no_matches" if not any("parent_full_prefix" in k or "historical_review_fingerprint" in k for k in rejected) else "completed_with_rejections",
             "historical_review_files_checked": len(history_files),
             "historical_review_rows_checked": history_rows,
             "candidate_rows_after_parent_and_history_dedup": len(unique),
             "candidate_parent_overlap_rows_rejected": sum(v for k, v in rejected.items() if "parent_full_prefix" in k),
             "candidate_history_overlap_rows_rejected": sum(v for k, v in rejected.items() if "historical_review_fingerprint" in k)}
    save(output / "history-dedup-audit.json", audit)
    manifest = {"kind": "openharmony_chinese_docs_independent_validation_pilot_r1",
        "status": "pending_human_review", "source_partition_sha256": digest(partition_path),
        "source_selection_sha256": digest(selection_path),
        "license_evidence_sha256": checksum(output / "license-evidence-manifest-r1.json"),
        "parent_manifest_sha256": checksum(base / "manifest.json"),
        "tokenizer_sha256": tokenizer_meta["tokenizer_sha256"],
        "source": {"repo": REPO, "commit": COMMIT, "role": "validation_only", "license": LICENSE},
        "documents": downloaded, "review_rows": len(rows),
        "candidate_validation_tokens_with_eos": token_count, "history_dedup_audit": audit,
        "rejected": dict(rejected), "human_review_completed": False,
        "candidate_pool_admitted": False, "training_ready": False,
        "training_started": False, "sft_allowed": False,
        "limitations": ["Technical documentation is not natural daily dialogue.",
            "Candidate rows are not approved until individually reviewed.",
            "The license excludes trademarks and separately licensed third-party content."]}
    save(output / "manifest.json", manifest)
    print(json.dumps({"status": manifest["status"], "review_rows": len(rows),
        "candidate_validation_tokens_with_eos": token_count, "history_dedup_audit": audit,
        "rejected": dict(rejected), "training_started": False}, ensure_ascii=False))


if __name__ == "__main__":
    main()
