"""Acquire a pinned, source-disjoint Glide Chinese documentation sample."""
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
sys.path.insert(0, str(Path(__file__).resolve().parent))
import sentencepiece as spm
from petlm.foundation_diagnostics import compact
from petlm.pretrain_increment import canonical_hashes
from petlm.run import checksum
from petlm.wikimedia_prose import fingerprints, normalize
from acquire_javaguide_validation import clean_blocks, quality_reason

REPO = "Muyangmin/glide-docs-cn"
COMMIT = "5a258e14eea4a0f5565e791735096a65e1ccf48e"
LICENSE = "CC-BY-4.0"
LICENSE_URL = "https://creativecommons.org/licenses/by/4.0/"
ATTRIBUTION = "Glide 中文文档翻译项目 contributors; original project: Bumptech Glide"
BATCH = "glide-docs-validation-r1b"
FILES = [
    "_posts/2015-05-17-getting-started.md",
    "_posts/2017-05-24-caching.md",
    "_posts/2017-01-09-debugging.md",
    "_posts/2017-03-14-configuration.md",
    "_posts/2015-05-21-transformations.md",
    "_posts/2017-05-10-about.md",
]
MAX_ROWS = 18


def save(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def fetch(url: str):
    request = Request(url, headers={"User-Agent": "PetLMResearch/1.0 (pinned CC BY validation screening)"})
    with urlopen(request, timeout=45) as response:
        data = response.read()
        receipt = {"url": url, "final_url": response.geturl(), "http_status": response.status,
                   "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
                   "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    if receipt["http_status"] != 200:
        raise RuntimeError(f"unexpected HTTP response for {url}: {receipt['http_status']}")
    return data, receipt


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: acquire_glide_docs_validation_r1.py PROJECT_ROOT")
    project = Path(sys.argv[1]).resolve()
    cycle = project / "data/petlm/experiments/foundation-chinese-quality-cycle-r1"
    output = cycle / BATCH
    if (output / "manifest.json").exists():
        raise FileExistsError(output / "manifest.json")
    output.mkdir(parents=True, exist_ok=True)

    partition = {"kind": "glide_docs_validation_partition_r1",
        "status": "validation_role_and_files_fixed_before_body_fetch",
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "training_sources": [], "validation_sources": [REPO], "test_sources": [],
        "source_group_rule": "The repository and translation contributors are validation-only; selected text cannot enter training.",
        "source": {"repo": REPO, "commit": COMMIT, "role": "validation_only", "license": LICENSE,
            "license_url": LICENSE_URL, "attribution": ATTRIBUTION, "files": FILES,
            "scope": "Original Chinese prose from six Glide user-guide pages; exclude code, lists, tables, diagrams, external citations, and third-party text."},
        "training_started": False}
    partition_path = output / "source-partition-r1.json"
    save(partition_path, partition)
    selection = {"kind": "fixed_glide_docs_validation_selection_r1",
        "fixed_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_partition_sha256": checksum(partition_path),
        "documents": [{"repo": REPO, "commit": COMMIT, "path": f, "role": "validation_only",
                       "source_group": REPO, "license": LICENSE} for f in FILES]}
    selection_path = output / "source-selection-r1.json"
    save(selection_path, selection)

    evidence_dir = output / "license-evidence"
    evidence_dir.mkdir(exist_ok=True)
    receipts = {}
    base_url = f"https://raw.githubusercontent.com/{REPO}/{COMMIT}"
    for name in ("LICENSE", "README.md"):
        data, receipt = fetch(f"{base_url}/{name}")
        (evidence_dir / name).write_bytes(data)
        save(evidence_dir / f"{name}.receipt.json", receipt)
        receipts[name] = receipt
    license_text = (evidence_dir / "LICENSE").read_text(encoding="utf-8", errors="replace")
    readme = (evidence_dir / "README.md").read_text(encoding="utf-8", errors="replace")
    if "Attribution 4.0 International" not in license_text or "知识共享署名 4.0 国际许可协议" not in readme:
        raise RuntimeError("Pinned root LICENSE/README do not establish the CC BY 4.0 grant")
    if "Glide" not in readme or "4.x" not in readme or "简体中文翻译" not in readme:
        raise RuntimeError("Pinned README does not establish this repository as Glide Chinese translation")
    save(output / "license-evidence-manifest-r1.json", {
        "kind": "glide_chinese_translation_license_evidence_r1",
        "status": "pinned_repository_cc_by_4_0_and_translation_scope_verified",
        "interpretation": "Pinned root LICENSE states CC BY 4.0. Pinned README identifies the repository as the Glide 4.x Simplified Chinese documentation translation and states that it is community-maintained and unofficial. Only original Chinese prose is considered; embedded third-party text and non-text assets are excluded.",
        "partition_sha256": checksum(partition_path), "selection_sha256": checksum(selection_path), "files": receipts})

    raw_dir = output / "raw"
    downloaded = []
    for path in FILES:
        data, receipt = fetch(f"{base_url}/{path}")
        target = raw_dir / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        save(target.with_suffix(target.suffix + ".receipt.json"), receipt)
        downloaded.append({"path": path, "origin": f"https://github.com/{REPO}/blob/{COMMIT}/{path}",
            "history_url": f"https://github.com/{REPO}/commits/{COMMIT}/{path}",
            "raw_path": str(target.relative_to(output)), "sha256": receipt["sha256"], "bytes": receipt["bytes"]})

    base = project / "data/petlm/prepared-chinese-v26r1-strict"
    tokens = project / "data/petlm/tokens-chinese-v26r1-strict-24k"
    parent_meta = json.loads((base / "clean-index.meta.json").read_text(encoding="utf-8"))
    if checksum(base / "manifest.json") != parent_meta["snapshot_manifest_sha256"] or checksum(base / "clean-index.sqlite") != parent_meta["index_sha256"]:
        raise RuntimeError("Parent corpus index integrity check failed")
    tokenizer_meta = json.loads((tokens / "manifest.json").read_text(encoding="utf-8"))
    if checksum(tokens / "tokenizer.model") != tokenizer_meta["tokenizer_sha256"]:
        raise RuntimeError("Tokenizer integrity check failed")
    tokenizer = spm.SentencePieceProcessor(model_proto=(tokens / "tokenizer.model").read_bytes())

    history_files = [p for p in cycle.rglob("review.json") if p != output / "review.json"]
    history, history_rows = set(), 0
    for path in history_files:
        try:
            review = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if "pending" in str(review.get("status", "")):
            continue
        for row in review.get("rows", []):
            if (isinstance(row, dict) and isinstance(row.get("text"), str)
                    and row.get("human_decision") in ("pass", "fail", "reject", "approved")):
                history.update(fingerprints(row["text"]))
                history_rows += 1

    rejected, candidates = Counter(), []
    db = sqlite3.connect((base / "clean-index.sqlite").resolve().as_uri() + "?mode=ro", uri=True)
    try:
        for doc in downloaded:
            source = (output / doc["raw_path"]).read_text(encoding="utf-8-sig")
            source = re.sub(r"\A---\s*\n.*?\n---\s*\n", "", source, flags=re.S)
            for index, block in enumerate(clean_blocks(source)):
                block = normalize(block)
                block = re.sub(r"\]\s*\[\d+\]", "]", block)
                block = re.sub(r"\[\d+\]", "", block)
                block = re.sub(r"\[[^\]]+\]\[[^\]]+\]", lambda m: m.group(0).split("]")[0][1:], block)
                block = re.sub(r"\[([^\]]+)\]", r"\1", block)
                block = re.sub(r"\s+", " ", block).strip()
                reason = quality_reason(block)
                if reason:
                    rejected[f"{reason}/{doc['path']}"] += 1
                    continue
                if re.search(r"\blog\.tag\.\s|tag_name|标签\(tag\)\)|\[\d+\]|\]\s*\[\d+\]", block):
                    rejected[f"residual_reference_or_template/{doc['path']}"] += 1
                    continue
                full, prefix = canonical_hashes(block)
                if db.execute("SELECT 1 FROM hashes WHERE full=? OR prefix=? LIMIT 1", (full, prefix)).fetchone():
                    rejected[f"parent_full_prefix/{doc['path']}"] += 1
                    continue
                if fingerprints(block) & history:
                    rejected[f"historical_review_fingerprint/{doc['path']}"] += 1
                    continue
                ids = tokenizer.encode(block)
                if tokenizer.unk_id() in ids or compact(tokenizer.decode(ids)) != compact(block):
                    rejected[f"tokenizer_roundtrip/{doc['path']}"] += 1
                    continue
                candidates.append({"id": full, "source": REPO, "source_group": REPO, "text": block,
                    "split": "validation", "split_group": f"{REPO}:{doc['path']}", "source_path": doc["path"],
                    "origin": doc["origin"], "history_url": doc["history_url"], "attribution": ATTRIBUTION,
                    "license": LICENSE, "license_url": LICENSE_URL, "commit": COMMIT,
                    "raw_sha256": doc["sha256"], "block_index": index, "tokens_with_eos": len(ids) + 1,
                    "human_review_status": "pending", "human_decision": None, "training_eligible": False})
    finally:
        db.close()

    rows, seen = [], set()
    by_file = {doc["path"]: [] for doc in downloaded}
    for row in candidates:
        fp = fingerprints(row["text"])
        if fp & seen:
            rejected["candidate_fingerprint_duplicate"] += 1
            continue
        seen.update(fp)
        by_file[row["source_path"]].append(row)
    while len(rows) < MAX_ROWS and any(by_file.values()):
        for doc in downloaded:
            pool = by_file[doc["path"]]
            if pool and len(rows) < MAX_ROWS:
                rows.append(pool.pop(0))
    for index, row in enumerate(rows, 1):
        row["inspection_label"] = f"GLIDE-ZH-R1-{index:03d}"

    status = "pending_human_review" if len(rows) >= 8 else "screened_out_insufficient_quality_volume"
    review = {"status": status, "scope": "Only displayed rows are reviewable; no unshown candidate is admitted.",
        "source_roles_fixed_before_body_fetch": True, "parent_full_prefix_check": "completed",
        "historical_fingerprint_check": "completed", "historical_review_files_checked": len(history_files),
        "historical_review_rows_checked": history_rows, "rows": rows}
    save(output / "review.json", review)
    lines = ["# Glide 中文文档独立验证候选审核批次 r1", "",
        "仅用于独立验证，不进入训练。来源为固定提交的 Glide 中文文档翻译仓库；根 LICENSE 与 README 明示 CC BY 4.0。该译文为社区维护、非官方文档。保留源仓库和作者归属；代码、命令、列表、表格、图示、链接和第三方内容不纳入。",
        f"父模型索引及 {history_rows} 条历史审核文本已完成重复筛查；请逐条核验中文自然度、完整性、上下文、隐私和技术内容边界。", ""]
    for row in rows:
        lines += [f"## {row['inspection_label']} · 独立验证", f"文件：{row['source_path']}",
            f"来源：{row['origin']}", f"版本历史：{row['history_url']}", f"署名：{ATTRIBUTION}",
            f"许可：{LICENSE} · {LICENSE_URL}", "", row["text"], "",
            "人工结论：待审核", "审核人：", "理由：", ""]
    (output / "review.md").write_text("\n".join(lines), encoding="utf-8")

    audit = {"status": "completed", "parent_full_prefix_overlap_rows": sum(v for k, v in rejected.items() if k.startswith("parent_full_prefix/")),
        "historical_review_files_checked": len(history_files), "historical_review_rows_checked": history_rows,
        "historical_fingerprint_overlap_rows": sum(v for k, v in rejected.items() if k.startswith("historical_review_fingerprint/")),
        "candidate_rows_before_cap": len(candidates), "selected_rows": len(rows),
        "selected_validation_tokens_with_eos": sum(row["tokens_with_eos"] for row in rows), "rejected": dict(rejected)}
    save(output / "history-dedup-audit.json", audit)
    manifest = {"kind": "glide_docs_independent_validation_pilot_r1", "status": status,
        "source": {"repo": REPO, "commit": COMMIT, "role": "validation_only", "license": LICENSE},
        "documents": downloaded, "source_partition_sha256": checksum(partition_path),
        "source_selection_sha256": checksum(selection_path),
        "license_evidence_sha256": checksum(output / "license-evidence-manifest-r1.json"),
        "parent_manifest_sha256": checksum(base / "manifest.json"), "tokenizer_sha256": tokenizer_meta["tokenizer_sha256"],
        "review_rows": len(rows), "candidate_validation_tokens_with_eos": audit["selected_validation_tokens_with_eos"],
        "history_dedup_audit": audit, "human_review_completed": False, "candidate_pool_admitted": False,
        "training_ready": False, "training_started": False, "sft_allowed": False,
        "limitations": ["Community-maintained technical translation; not conversational or daily-life prose.",
            "Only individually approved displayed rows may count toward validation totals.",
            "Repository-level license is relied upon for selected original translation text; third-party materials excluded."]}
    save(output / "manifest.json", manifest)
    print(json.dumps({"status": status, "review_path": str(output / "review.md"), "rows": len(rows),
        "tokens": audit["selected_validation_tokens_with_eos"], "audit": audit, "training_started": False}, ensure_ascii=False))


if __name__ == "__main__":
    main()
