"""Acquire a small, pinned Apache Dubbo Chinese documentation validation pilot."""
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


REPO = "apache/dubbo-website"
COMMIT = "82129610f9b0ae9360c162cacb829ad770b27883"
LICENSE = "Apache-2.0"
LICENSE_URL = "https://www.apache.org/licenses/LICENSE-2.0"
ATTRIBUTION = "Apache Dubbo project and documentation contributors"
BATCH = "dubbo-docs-validation-r1b"
FILES = [
    "content/zh-cn/overview/what/overview.md",
    "content/zh-cn/docs/new-in-dubbo3.md",
]
MAX_ROWS = 8
STRUCTURE = re.compile(r"^\s*(?:#{1,6}\s|[-*+]\s|\d+[.)]\s|>|\||```|~~~)|!\[|https?://|www\.|\[[^\]]+\]\(", re.M)
CODELIKE = re.compile(r"</?[A-Za-z][^>]*>|\b(?:function\s*\(|const\s+\w+\s*=|let\s+\w+\s*=|return\s+|public\s+class)\b")
CONTENT = re.compile(r"自杀|自残|自伤|处方|服药|诊断|感染|癌症|赌博|博彩|枪支|弹药|爆炸物|色情")
END = re.compile(r"[。！？!?][”’」』）)\"]*$")
CONTEXT = re.compile(r"^(?:以上是|如下图|如图|如表|以下是)|(?:如图|如表|下图|上图|下表|上表|以下|下面|上面|上述|如下).{0,12}(?:所示|例子|内容|步骤|配置|代码|命令|表格)|请参阅|参见(?:上|下)文|在本节中|本章将|示例代码|更多信息请|参考链接")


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
    req = Request(url, headers={"User-Agent": "PetLMResearch/1.0 (pinned Apache Dubbo Chinese docs screening)"})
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
    _, body = split_frontmatter(markdown)
    body = re.sub(r"<!--.*?-->", " ", body, flags=re.S)
    body = re.sub(r"```.*?```|~~~.*?~~~", " ", body, flags=re.S)
    body = re.sub(r"(?is)<table\b.*?</table>", " ", body)
    body = re.sub(r"(?m)^\s*\|.*(?:\n|$)", " ", body)
    body = re.sub(r"!\[([^\]]*)\]\([^)]*\)", " ", body)
    body = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", body)
    body = re.sub(r"\[([^\]]+)\]\[[^\]]*\]", r"\1", body)
    body = re.sub(r"\{\{%.*?%\}\}", " ", body, flags=re.S)
    body = re.sub(r"<[^>]+>", " ", body)
    blocks, lines = [], []
    structural = re.compile(r"^\s*(?:#{1,6}\s|[-*+]\s|\d+[.)]\s|>|\||```|~~~|!\[)")

    def flush():
        if lines:
            blocks.append(" ".join(line.strip() for line in lines))
            lines.clear()

    for line in body.splitlines():
        if not line.strip():
            flush()
        elif structural.search(line):
            flush()
        else:
            lines.append(line)
    flush()
    cleaned = []
    for block in blocks:
        block = re.sub(r"`([^`]*)`", r"\1", block)
        block = re.sub(r"\*\*(.*?)\*\*|__(.*?)__", lambda m: m.group(1) or m.group(2), block)
        block = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"\1", block)
        cleaned.append(block)
    return cleaned


def quality_reason(text: str):
    if not 75 <= len(text) <= 1500:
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
    if len(re.findall(r"[\u3400-\u9fff]", normalized)) / max(1, len(normalized)) < .60:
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
    ledger = Path(sys.argv[2]).resolve()
    output = ledger / "data/petlm/experiments/foundation-chinese-quality-cycle-r1" / BATCH
    if (output / "manifest.json").exists():
        raise FileExistsError(output)
    output.mkdir(parents=True, exist_ok=True)

    partition = {
        "kind": "apache_dubbo_chinese_docs_validation_partition_r1",
        "status": "validation_role_fixed_before_text_download",
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "training_sources": [], "validation_sources": [REPO], "test_sources": [],
        "source_group_rule": "This pinned Apache Dubbo official-site documentation source group is validation-only and cannot be used for training.",
        "source": {"repo": REPO, "commit": COMMIT, "role": "validation_only",
                   "license": LICENSE, "license_url": LICENSE_URL,
                   "attribution": ATTRIBUTION, "files": FILES,
                   "content_scope": "Original Chinese explanatory documentation prose only; blog posts, code, examples, links, assets, and third-party material excluded."},
        "training_started": False,
    }
    partition_path = output / "source-partition-r1.json"
    save(partition_path, partition)
    selection = {"kind": "fixed_apache_dubbo_chinese_validation_document_selection_r1",
                 "fixed_at_utc": datetime.now(timezone.utc).isoformat(),
                 "source_partition_sha256": digest(partition_path),
                 "documents": [{"repo": REPO, "commit": COMMIT, "path": path,
                                "role": "validation_only", "source_group": REPO,
                                "license": LICENSE} for path in FILES]}
    selection_path = output / "source-selection-r1.json"
    save(selection_path, selection)

    evidence_dir = output / "license-evidence"
    evidence_dir.mkdir(parents=True, exist_ok=True)
    evidence = {}
    base_url = f"https://raw.githubusercontent.com/{REPO}/{COMMIT}"
    for name, path in (("repository-license.txt", "LICENSE"), ("repository-readme.md", "README.md")):
        data, receipt = fetch(f"{base_url}/{path}")
        dest = evidence_dir / name
        dest.write_bytes(data)
        save(dest.with_suffix(dest.suffix + ".receipt.json"), receipt)
        evidence[name] = receipt
    license_text = (evidence_dir / "repository-license.txt").read_text(encoding="utf-8")
    readme = (evidence_dir / "repository-readme.md").read_text(encoding="utf-8")
    if "Apache License" not in license_text or "Version 2.0" not in license_text:
        raise ValueError("Pinned repository license is not Apache-2.0")
    if "Dubbo official website" not in readme or "markdown source files of the Dubbo documentation" not in readme:
        raise ValueError("Pinned README does not identify this repository as the official documentation source")
    save(output / "license-evidence-manifest-r1.json", {
        "kind": "apache_dubbo_chinese_docs_text_license_evidence_r1",
        "status": "repository_apache_2_license_and_official_documentation_scope_verified",
        "interpretation": "At the pinned revision, the root LICENSE grants Apache License 2.0 rights and the README identifies the repository as the source for the Dubbo official website and its Markdown documentation. This batch is restricted to official Chinese explanatory docs; separate third-party content and assets are excluded. Retain attribution and license evidence.",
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
                           "attribution": ATTRIBUTION,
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

    cycle = ledger / "data/petlm/experiments/foundation-chinese-quality-cycle-r1"
    history_files = [p for p in cycle.rglob("review.json") if p != output / "review.json"]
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
                    "source_path": doc["path"], "title": doc.get("title"),
                    "origin": doc["origin"], "history_url": doc["history_url"],
                    "attribution": ATTRIBUTION, "license": LICENSE, "license_url": LICENSE_URL,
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
    lines = ["# Apache Dubbo 中文文档独立验证候选审核批次 r1b", "",
        "用途仅限独立验证，不进入训练。固定 Apache Dubbo 官方网站文档仓库提交；根目录 LICENSE 为 Apache-2.0，README 说明仓库保存官方站点 Markdown 文档。仅保留官方中文说明正文，排除博客、代码、示例、链接、图片和第三方材料。",
        f"已对父模型全文/前缀索引和 {history_rows} 条已有明确审核结论的历史样本进行排重；展示候选仍须逐条审核。", ""]
    for i, row in enumerate(rows, 1):
        lines.extend([f"## DUBBO-ZH-R1B-{i:03d} · 独立验证", f"文件：{row['source_path']}",
            f"标题：{row.get('title') or '未标注'}", f"来源：{row['origin']}",
            f"作者历史：{row['history_url']}", f"署名：{ATTRIBUTION}",
            f"许可：Apache-2.0 · {LICENSE_URL}", "", row["text"], "",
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
    manifest = {"kind": "apache_dubbo_chinese_docs_independent_validation_pilot_r1",
        "status": "pending_human_review", "source_partition_sha256": digest(partition_path),
        "source_selection_sha256": digest(selection_path),
        "license_evidence_sha256": checksum(output / "license-evidence-manifest-r1.json"),
        "parent_manifest_sha256": checksum(base / "manifest.json"),
        "tokenizer_sha256": tokenizer_meta["tokenizer_sha256"],
        "source": {"repo": REPO, "commit": COMMIT, "role": "validation_only", "license": LICENSE},
        "documents": downloaded, "batch_revision": "r1b", "review_rows": len(rows),
        "candidate_validation_tokens_with_eos": token_count, "history_dedup_audit": audit,
        "rejected": dict(rejected), "human_review_completed": False,
        "candidate_pool_admitted": False, "training_ready": False,
        "training_started": False, "sft_allowed": False,
        "limitations": ["Technical documentation is not natural daily dialogue.",
            "Candidate rows are not approved until individually reviewed.",
            "The sample is not a frozen blind benchmark."]}
    save(output / "manifest.json", manifest)

    relative = f"data/petlm/experiments/foundation-chinese-quality-cycle-r1/{BATCH}"
    readiness_path = cycle / "corpus-readiness-r1.json"
    readiness = json.loads(readiness_path.read_text(encoding="utf-8"))
    old_batch = "dubbo-docs-validation-r1"
    old_output = cycle / old_batch
    if (old_output / "manifest.json").exists():
        old_manifest_path = old_output / "manifest.json"
        old_manifest = json.loads(old_manifest_path.read_text(encoding="utf-8"))
        old_manifest["status"] = "withdrawn_before_human_review_quality_screen_failure"
        old_manifest["withdrawal_reason"] = "Initial extraction merged headings and list fragments into candidate prose; withdrawn before user review and excluded from all approved totals."
        old_manifest["candidate_pool_admitted"] = False
        old_manifest["training_started"] = False
        save(old_manifest_path, old_manifest)
        old_review_path = old_output / "review.json"
        if old_review_path.exists():
            old_review = json.loads(old_review_path.read_text(encoding="utf-8"))
            old_review["status"] = "withdrawn_before_human_review"
            old_review["withdrawal_reason"] = old_manifest["withdrawal_reason"]
            for old_row in old_review.get("rows", []):
                old_row["human_review_status"] = "withdrawn"
                old_row["human_decision"] = "withdrawn"
            save(old_review_path, old_review)
        old_review_md = old_output / "review.md"
        if old_review_md.exists():
            old_text = old_review_md.read_text(encoding="utf-8")
            old_text = "本批已于人工审核前撤回：段落提取混入标题/列表片段，请勿审核或纳入语料。\n\n" + old_text.replace("人工结论：待审核", "人工结论：已撤回，不审核")
            old_review_md.write_text(old_text, encoding="utf-8")
        previous = readiness.get("pending_candidate_pilots", {}).get(old_batch)
        if previous:
            previous["status"] = "withdrawn_before_human_review_quality_screen_failure"
            previous["approved_tokens"] = 0
            previous["training_started"] = False
    readiness.setdefault("pending_candidate_pilots", {})[BATCH] = {
        "path": f"{relative}/manifest.json", "review_path": f"{relative}/review.md",
        "source": REPO, "role": "validation_only", "rows": len(rows),
        "candidate_validation_tokens": token_count, "license": LICENSE,
        "status": "pending_human_review", "approved_tokens": 0,
        "training_started": False}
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
    status.setdefault("artifacts", {})[BATCH] = {
        "path": f"{relative}/manifest.json", "sha256": checksum(output / "manifest.json")}
    if old_batch in status.get("artifacts", {}):
        status["artifacts"][old_batch]["sha256"] = checksum(old_output / "manifest.json")
    status["artifacts"]["corpus_readiness_audit"]["sha256"] = checksum(readiness_path)
    status["next_action"] = f"Review the {len(rows)} displayed Apache Dubbo Chinese validation candidates in {relative}/review.md; candidates remain excluded from approved corpus totals until individually accepted. Foundation training and SFT remain disabled."
    save(status_path, status)
    print(json.dumps({"status": manifest["status"], "review_path": str(output / "review.md"),
        "review_rows": len(rows), "candidate_validation_tokens_with_eos": token_count,
        "history_dedup_audit": audit, "rejected": dict(rejected),
        "approved_tokens_added": 0, "training_started": False}, ensure_ascii=False))


if __name__ == "__main__":
    main()
