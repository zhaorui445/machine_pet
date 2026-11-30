"""Acquire a pinned, validation-only sample from TensorFlow Chinese docs."""
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import sys
from urllib.request import Request, urlopen

import sentencepiece as spm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from petlm.foundation_diagnostics import compact
from petlm.pretrain_increment import CARD, CN_ID, EMAIL, PHONE, PRIVATE_DETAIL, canonical_hashes
from petlm.run import checksum
from petlm.wikimedia_prose import fingerprints, normalize


REPO = "tensorflow/docs-l10n"
COMMIT = "7cb584af651df3863a3bebc93674163f8dc6db7b"
BATCH = "tensorflow-docs-l10n-validation-r1"
LICENSE = "Apache-2.0"
LICENSE_URL = f"https://github.com/{REPO}/blob/{COMMIT}/LICENSE"
ATTRIBUTION = "The TensorFlow Authors and TensorFlow Docs Chinese community translators"
FILES = [
    "site/zh-cn/guide/keras.md",
    "site/zh-cn/guide/profiler.md",
    "site/zh-cn/guide/data_performance_analysis.md",
    "site/zh-cn/guide/create_op.md",
]
MAX_ROWS = 16


def save(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fetch(url: str):
    request = Request(url, headers={"User-Agent": "PetLMResearch/1.0 (pinned Chinese docs license screening)"})
    with urlopen(request, timeout=45) as response:
        data = response.read()
        receipt = {"url": url, "final_url": response.geturl(), "http_status": response.status,
                   "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
                   "bytes": len(data), "sha256": digest(data)}
    if receipt["http_status"] != 200:
        raise RuntimeError(f"unexpected response status for {url}: {receipt['http_status']}")
    return data, receipt


def clean_blocks(markdown: str):
    blocks, current, fence = [], [], None

    def flush():
        nonlocal current
        block = " ".join(current).strip()
        current = []
        if not block:
            return
        block = re.sub(r"<!--.*?-->", " ", block)
        block = re.sub(r"<[^>]+>", " ", block)
        block = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", block)
        block = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", block)
        block = re.sub(r"`([^`]*)`", r"\1", block)
        block = re.sub(r"\*\*([^*]+)\*\*|__([^_]+)__", r"\1\2", block)
        block = re.sub(r"\*([^*]+)\*|_([^_]+)_", r"\1\2", block)
        block = re.sub(r"\s+", " ", block).strip()
        if block:
            blocks.append(block)

    for line in markdown.splitlines():
        marker = re.match(r"^\s*(```+|~~~+)", line)
        if marker:
            flush()
            char = marker.group(1)[0]
            fence = None if fence == char else char
            continue
        if fence:
            continue
        if not line.strip():
            flush()
            continue
        if line.lstrip().startswith(":::"):
            flush()
            continue
        if re.match(r"^\s*(?:#{1,6}\s|[-*+]\s|\d+[.)]\s|\||>|<!--|<script|<style)", line):
            flush()
            continue
        current.append(line.strip())
    flush()
    yield from blocks


def quality_reason(text: str):
    if not 100 <= len(text) <= 1800:
        return "length"
    if any(pattern.search(text) for pattern in (PHONE, EMAIL, CN_ID, CARD, PRIVATE_DETAIL)):
        return "personal_or_contact_pattern"
    if re.search(r"(?:TODO|FIXME|https?://|www\.|\{\{|\}\}|\[.*?\]\()", text, re.I):
        return "markup_or_external_link"
    if re.search(r"[。！？][。！？]|\s{2,}|\b(?:undefined|null)\b", text):
        return "formatting_artifact"
    if len(re.findall(r"[\u3400-\u9fff]", text)) / max(1, len(text)) < .48:
        return "low_chinese_ratio"
    if len(re.findall(r"[。！？!?]", text)) < 2 or not re.search(r"[。！？!?][”’」』）)\"]*$", text):
        return "incomplete_sentence"
    if re.search(r"(?:的的|了了|。。|，，|,,|\.\.)", text):
        return "obvious_text_defect"
    if re.match(r"^(?:以上|上述|下图|上图|如图|本页|本章|下一页|接下来|因此|此外|但是)", text):
        return "context_dependent"
    return None


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: acquire_tensorflow_docs_l10n_validation.py PROJECT_ROOT")
    project = Path(sys.argv[1]).resolve()
    cycle = project / "data/petlm/experiments/foundation-chinese-quality-cycle-r1"
    output = cycle / BATCH
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)

    partition = {"kind": "tensorflow_docs_l10n_validation_partition_r1",
        "status": "validation_role_and_files_fixed_before_body_download",
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "training_sources": [], "validation_sources": [REPO], "test_sources": [],
        "source_group_rule": "All selected TensorFlow Chinese docs are validation-only; no source group enters training.",
        "source": {"repo": REPO, "commit": COMMIT, "role": "validation_only",
            "license": LICENSE, "license_url": LICENSE_URL, "attribution": ATTRIBUTION,
            "files": FILES, "content_scope": "Selected Chinese guide prose only; code, notebooks, tables, dataset cards, assets, links and third-party material excluded."},
        "training_started": False}
    partition_path = output / "source-partition-r1.json"
    save(partition_path, partition)
    selection = {"kind": "fixed_tensorflow_docs_l10n_validation_selection_r1",
        "fixed_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_partition_sha256": checksum(partition_path),
        "documents": [{"repo": REPO, "commit": COMMIT, "path": path,
            "role": "validation_only", "source_group": REPO, "license": LICENSE} for path in FILES]}
    selection_path = output / "source-selection-r1.json"
    save(selection_path, selection)

    evidence_dir = output / "license-evidence"
    evidence = {}
    for name, path in [("repository-license", "LICENSE"), ("repository-readme", "README.md"),
                       ("chinese-translation-readme", "site/zh-cn/README.md")]:
        data, receipt = fetch(f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/{path}")
        (evidence_dir / f"{name}.txt").parent.mkdir(parents=True, exist_ok=True)
        (evidence_dir / f"{name}.txt").write_bytes(data)
        save(evidence_dir / f"{name}.receipt.json", receipt)
        evidence[name] = receipt
    root_readme = (evidence_dir / "repository-readme.txt").read_text(encoding="utf-8")
    zh_readme = (evidence_dir / "chinese-translation-readme.txt").read_text(encoding="utf-8")
    root_license = (evidence_dir / "repository-license.txt").read_text(encoding="utf-8")
    if "translations of the technical content" not in root_readme or "Apache License" not in root_readme:
        raise RuntimeError("Repository README does not establish documentation translation scope and license")
    if "Apache License" not in root_license or "非官方翻译" not in zh_readme:
        raise RuntimeError("Repository license or Chinese translation scope could not be verified")
    license_evidence = {"kind": "tensorflow_docs_l10n_license_evidence_r1",
        "status": "repository_apache_license_and_translation_scope_verified",
        "interpretation": "The repository README says the project contains translations of technical content and Jupyter notebooks published on tensorflow.org and points to Apache License 2.0. The zh-cn README calls these community translations, not official translations. This batch applies the pinned repository Apache-2.0 terms to selected prose, retains attribution, and excludes third-party material; human translation quality and upstream provenance still require review.",
        "partition_sha256": checksum(partition_path), "selection_sha256": checksum(selection_path),
        "files": evidence}
    save(output / "license-evidence-manifest-r1.json", license_evidence)

    raw_dir = output / "raw"
    downloaded = {}
    for rel in FILES:
        data, receipt = fetch(f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/{rel}")
        path = raw_dir / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        save(path.with_suffix(path.suffix + ".receipt.json"), receipt)
        downloaded[rel] = {"path": rel, "repo": REPO, "commit": COMMIT,
            "url": receipt["url"], "sha256": receipt["sha256"], "bytes": receipt["bytes"]}

    base = project / "data/petlm/prepared-chinese-v26r1-strict"
    token_dir = project / "data/petlm/tokens-chinese-v26r1-strict-24k"
    parent_meta = json.loads((base / "clean-index.meta.json").read_text(encoding="utf-8"))
    if checksum(base / "manifest.json") != parent_meta["snapshot_manifest_sha256"] or checksum(base / "clean-index.sqlite") != parent_meta["index_sha256"]:
        raise RuntimeError("parent corpus index integrity check failed")
    token_meta = json.loads((token_dir / "manifest.json").read_text(encoding="utf-8"))
    if checksum(token_dir / "tokenizer.model") != token_meta["tokenizer_sha256"]:
        raise RuntimeError("tokenizer integrity check failed")
    tokenizer = spm.SentencePieceProcessor(model_proto=(token_dir / "tokenizer.model").read_bytes())

    historical, history_rows = set(), 0
    history_files = [p for p in cycle.rglob("review.json") if p != output / "review.json"]
    for path in history_files:
        try:
            old = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if "pending" in old.get("status", ""):
            continue
        for row in old.get("rows", []):
            if row.get("human_decision") in ("pass", "fail", "reject") and row.get("text"):
                historical.update(fingerprints(row["text"]))
                history_rows += 1

    db = sqlite3.connect((base / "clean-index.sqlite").resolve().as_uri() + "?mode=ro", uri=True)
    candidates, rejected = [], Counter()
    try:
        for rel in FILES:
            text = (raw_dir / rel).read_text(encoding="utf-8-sig")
            for index, block in enumerate(clean_blocks(text)):
                block = normalize(block)
                reason = quality_reason(block)
                if reason:
                    rejected[f"{reason}/{rel}"] += 1
                    continue
                full, prefix = canonical_hashes(block)
                if db.execute("SELECT 1 FROM hashes WHERE full=? OR prefix=? LIMIT 1", (full, prefix)).fetchone():
                    rejected[f"parent_full_prefix/{rel}"] += 1
                    continue
                if fingerprints(block) & historical:
                    rejected[f"historical_review_fingerprint/{rel}"] += 1
                    continue
                encoded = tokenizer.encode(block)
                if tokenizer.unk_id() in encoded or compact(tokenizer.decode(encoded)) != compact(block):
                    rejected[f"tokenizer_roundtrip/{rel}"] += 1
                    continue
                candidates.append({"id": full, "source": REPO, "source_group": REPO,
                    "text": block, "split": "validation", "split_group": f"{REPO}:{rel}",
                    "source_path": rel, "origin": f"https://github.com/{REPO}/blob/{COMMIT}/{rel}",
                    "history_url": f"https://github.com/{REPO}/commits/{COMMIT}/{rel}",
                    "attribution": ATTRIBUTION, "license": LICENSE, "license_url": LICENSE_URL,
                    "commit": COMMIT, "raw_sha256": downloaded[rel]["sha256"],
                    "block_index": index, "tokens_with_eos": len(encoded) + 1,
                    "human_review_status": "pending", "human_decision": None,
                    "reviewer": None, "training_eligible": False})
    finally:
        db.close()

    rows, seen, by_file = [], set(), {}
    for row in candidates:
        fp = fingerprints(row["text"])
        if fp & seen:
            rejected["candidate_fingerprint_duplicate"] += 1
            continue
        seen.update(fp)
        by_file.setdefault(row["source_path"], []).append(row)
    while len(rows) < MAX_ROWS and any(by_file.values()):
        for rel in FILES:
            if by_file.get(rel) and len(rows) < MAX_ROWS:
                rows.append(by_file[rel].pop(0))
    for i, row in enumerate(rows, 1):
        row["inspection_label"] = f"TF-ZH-R1-{i:03d}"

    status = "pending_human_review" if len(rows) >= 8 else "screening_failed_insufficient_quality_volume"
    review = {"status": status, "scope": "Only displayed rows are reviewable; no unshown candidate is admitted.",
        "source_roles_fixed_before_body_download": True,
        "parent_full_prefix_check": "completed", "historical_review_fingerprint_check": "completed",
        "historical_review_files_checked": len(history_files),
        "historical_review_rows_checked": history_rows, "rows": rows}
    save(output / "review.json", review)
    lines = ["# TensorFlow 中文文档独立验证候选审核批次 r1", "",
        "用途仅限独立验证，不进入训练。固定 TensorFlow 文档翻译仓库提交和逐文件哈希。仓库 LICENSE 为 Apache-2.0；仓库 README 说明其包含 tensorflow.org 技术文档译文，但中文 README 标注为社区非官方翻译。仅提取所选指南的中文说明段落，排除代码、笔记本、数据集卡片、链接、表格、图像和第三方内容。",
        f"已对父模型全文/前缀索引及 {history_rows} 条历史明确审核文本查重；以下候选仍需逐条人工检查翻译自然度、完整性及上游来源。", ""]
    for row in rows:
        lines += [f"## {row['inspection_label']} · 独立验证", f"文件：{row['source_path']}",
            f"来源：https://github.com/{REPO}/blob/{COMMIT}/{row['source_path']}",
            f"作者历史：{row['history_url']}", f"署名：{ATTRIBUTION}",
            f"许可：{LICENSE} · {LICENSE_URL}", "", row["text"], "",
            "人工结论：待审核", "审核人：", "理由：", ""]
    (output / "review.md").write_text("\n".join(lines), encoding="utf-8")
    audit = {"status": "completed", "historical_review_files_checked": len(history_files),
        "historical_review_rows_checked": history_rows, "candidate_rows_before_batch_cap": len(candidates),
        "selected_rows": len(rows), "selected_validation_tokens_with_eos": sum(r["tokens_with_eos"] for r in rows),
        "candidate_parent_overlap_rows_rejected": sum(v for k, v in rejected.items() if k.startswith("parent_full_prefix/")),
        "candidate_history_overlap_rows_rejected": sum(v for k, v in rejected.items() if k.startswith("historical_review_fingerprint/")),
        "rejected": dict(rejected)}
    save(output / "history-dedup-audit.json", audit)
    save(output / "manifest.json", {"kind": "tensorflow_docs_l10n_validation_pilot_r1",
        "status": status, "source_partition_sha256": checksum(partition_path),
        "source_selection_sha256": checksum(selection_path),
        "license_evidence_sha256": checksum(output / "license-evidence-manifest-r1.json"),
        "parent_manifest_sha256": checksum(base / "manifest.json"),
        "tokenizer_sha256": token_meta["tokenizer_sha256"],
        "source": {"repo": REPO, "commit": COMMIT, "role": "validation_only", "license": LICENSE},
        "documents": list(downloaded.values()), "review_rows": len(rows),
        "candidate_validation_tokens_with_eos": sum(r["tokens_with_eos"] for r in rows),
        "history_dedup_audit": audit, "rejected": dict(rejected),
        "human_review_completed": False, "candidate_pool_admitted": False,
        "training_ready": False, "training_started": False, "sft_allowed": False,
        "limitations": ["Chinese README identifies these as community, nonofficial translations.",
            "Translation accuracy and upstream content ownership require human review.",
            "Candidate rows are not approved until individually reviewed."]})
    print(json.dumps({"status": status, "review_path": str(output / "review.md"),
        "rows": len(rows), "tokens": sum(r["tokens_with_eos"] for r in rows),
        "audit": audit, "training_started": False}, ensure_ascii=False))


if __name__ == "__main__":
    main()
