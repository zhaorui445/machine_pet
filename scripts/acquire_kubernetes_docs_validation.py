"""Acquire a small, pinned Kubernetes Chinese documentation validation pilot."""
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


REPO = "kubernetes/website"
COMMIT = "6b3690e2fa211aa3abe4c9d1e39a78d4a8cc2401"
LICENSE = "CC-BY-4.0"
LICENSE_URL = "https://creativecommons.org/licenses/by/4.0/"
FILES = [
    "content/zh-cn/docs/concepts/overview/components.md",
    "content/zh-cn/docs/concepts/overview/kubectl.md",
    "content/zh-cn/docs/concepts/architecture/nodes.md",
    "content/zh-cn/docs/concepts/architecture/self-healing.md",
]
MAX_ROWS = 12
STRUCTURE = re.compile(r"^\s*(?:#{1,6}\s|[-*+]\s|\d+[.)]\s|>|\||```|~~~)|!\[|https?://|www\.|\[[^\]]+\]\(", re.M)
CODELIKE = re.compile(r"</?[A-Za-z][^>]*>|\{\s*\}|\b(?:kubectl\s+\w+|apiVersion:|kind: Pod|metadata:|spec:|containers:)")
CONTENT = re.compile(r"自杀|自残|自伤|处方|服药|诊断|感染|癌症|赌博|博彩|枪支|弹药|爆炸物|色情")
END = re.compile(r"[。！？!?][”’」』）)\"]*$")
CONTEXT = re.compile(r"(?:如图|如表|下图|上图|下表|上表|以下|下面|上面|上述|如下).{0,12}(?:所示|例子|内容|步骤|配置|代码|命令|表格)|请参阅|参见(?:上|下)文|在本节中|本章将")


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
    req = Request(url, headers={"User-Agent": "PetLMResearch/1.0 (pinned Kubernetes Chinese docs screening)"})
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
    authors_match = re.search(r"(?ms)^authors:\s*\n((?:\s+-\s+.*\n?)+)", fm)
    authors = re.findall(r"(?m)^\s+-\s+[\"']?(.*?)[\"']?\s*$", authors_match.group(1)) if authors_match else []
    return {"title": title_match.group(1).strip() if title_match else None,
            "authors": authors}, markdown[match.end():]


def clean_blocks(markdown: str):
    metadata, body = split_frontmatter(markdown)
    body = re.sub(r"<!--.*?-->", " ", body, flags=re.S)
    body = re.sub(r"```.*?```|~~~.*?~~~", " ", body, flags=re.S)
    body = re.sub(r"\{\{<\s*glossary_tooltip\s+text=[\"']([^\"']+)[\"'][^>]*>\}\}", r"\1", body)
    body = re.sub(r"\{\{[%<].*?[>%]\}\}", " ", body, flags=re.S)
    body = re.sub(r"!\[([^\]]*)\]\([^)]*\)", " ", body)
    body = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", body)
    body = re.sub(r"\[([^\]]+)\]\[[^\]]*\]", r"\1", body)
    body = re.sub(r"(?m)^\s*#{1,6}\s+", "", body)
    body = re.sub(r"(?m)^\s*[-*+]\s+", "", body)
    body = re.sub(r"`([^`]*)`", r"\1", body)
    body = re.sub(r"\*\*(.*?)\*\*|__(.*?)__", lambda m: m.group(1) or m.group(2), body)
    body = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"\1", body)
    return metadata, re.split(r"\n\s*\n+", body)


def quality_reason(text: str):
    if not 70 <= len(text) <= 1600:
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
    if len(re.findall(r"[。！？!?]", text)) < 2 or not END.search(text):
        return "incomplete_sentences"
    if re.search(r"(?:的的|了了|。。|，，|,,|\.\.)", text):
        return "obvious_text_defect"
    if re.search(r"(?:中的|由于|假设)\s*[,，。)]|假设\s+已|\(\s*\)", text):
        return "removed_example_left_sentence_incomplete"
    return None


def main():
    project = Path(sys.argv[1]).resolve()
    output = project / "data/petlm/experiments/foundation-chinese-quality-cycle-r1/kubernetes-docs-validation-r1b"
    if (output / "manifest.json").exists():
        raise FileExistsError(output)
    output.mkdir(parents=True, exist_ok=True)

    partition = {
        "kind": "kubernetes_chinese_docs_validation_partition_r1",
        "status": "validation_role_fixed_before_text_download",
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "training_sources": [], "validation_sources": [REPO], "test_sources": [],
        "source_group_rule": "This Kubernetes documentation source group is validation-only and cannot be used for training.",
        "source": {"repo": REPO, "commit": COMMIT, "role": "validation_only",
                   "license": LICENSE, "license_url": LICENSE_URL,
                   "files": FILES,
                   "content_scope": "Original Chinese prose only; code, commands, configuration, tables, diagrams, links, and third-party materials excluded."},
        "training_started": False,
    }
    partition_path = output / "source-partition-r1.json"
    save(partition_path, partition)
    selection = {"kind": "fixed_kubernetes_validation_document_selection_r1",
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
                       ("chinese-localization-readme.md", "content/zh-cn/README.md")):
        data, receipt = fetch(f"{base_url}/{path}")
        dest = evidence_dir / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        save(dest.with_suffix(dest.suffix + ".receipt.json"), receipt)
        evidence[name] = receipt
    license_text = (evidence_dir / "license.txt").read_text(encoding="utf-8")
    repo_readme = (evidence_dir / "repository-readme.md").read_text(encoding="utf-8")
    zh_readme = (evidence_dir / "chinese-localization-readme.md").read_text(encoding="utf-8")
    if "Attribution 4.0 International" not in license_text:
        raise ValueError("Repository license is not CC BY 4.0")
    if "Kubernetes website and documentation" not in repo_readme or "Kubernetes 网站和文档" not in zh_readme:
        raise ValueError("Repository and Chinese README do not establish documentation scope")
    save(output / "license-evidence-manifest-r1.json", {
        "kind": "kubernetes_chinese_docs_text_license_evidence_r1",
        "status": "repository_cc_by_4_0_for_documentation_project",
        "interpretation": "The pinned root LICENSE is CC BY 4.0. The pinned repository README identifies the repository as the Kubernetes website/documentation, and its Chinese localization README identifies the Chinese site as Kubernetes documentation. The license file does not enumerate per-file exceptions; use only original prose and exclude code, configuration, diagrams, tables, and third-party materials. Preserve attribution and license URL.",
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
        doc_authors = metadata.get("authors") or ["Kubernetes documentation contributors"]
        downloaded.append({**doc, "title": metadata.get("title"), "document_authors": doc_authors,
                           "attribution": "; ".join(doc_authors),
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
    lines = ["# Kubernetes 中文文档独立验证候选审核批次 r1", "",
        "用途仅限独立验证，不进入训练。固定 Kubernetes 官方文档仓库提交；根 LICENSE 为 CC BY 4.0，仓库 README 与中文本地化 README 均标明这是 Kubernetes 网站/文档。保留作者署名与许可链接；只选中文正文，代码、配置、表格、图示、链接及第三方内容排除。", 
        f"已对父模型全文/前缀索引和 {history_rows} 条已有明确审核结论的历史样本进行排重；展示条目仍需逐条审核。", ""]
    for i, row in enumerate(rows, 1):
        lines.extend([f"## K8S-ZH-R1-{i:03d} · 独立验证", f"文件：{row['source_path']}",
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
    manifest = {"kind": "kubernetes_chinese_docs_independent_validation_pilot_r1",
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
            "The root license applies to a documentation website repository; excluded material may be governed by other rights."]}
    save(output / "manifest.json", manifest)
    print(json.dumps({"status": manifest["status"], "review_rows": len(rows),
        "candidate_validation_tokens_with_eos": token_count, "history_dedup_audit": audit,
        "rejected": dict(rejected), "training_started": False}, ensure_ascii=False))


if __name__ == "__main__":
    main()
