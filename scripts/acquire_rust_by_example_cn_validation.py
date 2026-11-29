"""Acquire a pinned Rust By Example Chinese validation-only pilot.

This script performs provenance, license, parent-index, historical-review and
quality screening.  It never admits data to training and leaves all rows
pending human review.
"""
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import sys
import zipfile

import sentencepiece as spm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from petlm.foundation_diagnostics import compact
from petlm.pretrain_increment import (CARD, CN_ID, EMAIL, PHONE,
                                       PRIVATE_DETAIL, canonical_hashes)
from petlm.run import checksum
from petlm.wikimedia_prose import fingerprints, normalize


REPO = "rust-lang-cn/rust-by-example-cn"
COMMIT = "94ef6ea187d7de79e569ce59e8250090e8be2289"
BATCH = "rust-by-example-cn-validation-r1c"
LICENSE = "MIT OR Apache-2.0"
LICENSE_URL = "https://github.com/rust-lang-cn/rust-by-example-cn/blob/" + COMMIT + "/README.md#授权协议"
ATTRIBUTION = "rust-lang-cn/rust-by-example-cn contributors; upstream Rust By Example contributors"
FILES = [
    "src/hello.md", "src/variable_bindings.md", "src/types.md",
    "src/flow_control.md", "src/primitives/array.md", "src/trait.md",
    "src/error.md", "src/std.md", "src/testing.md",
]


def save(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def zip_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def clean_blocks(markdown: str):
    """Yield intact prose paragraphs, never joining text across code blocks."""
    blocks, current, fence = [], [], None

    def flush():
        nonlocal current
        block = " ".join(current).strip()
        current = []
        if not block:
            return
        block = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", block)
        block = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", block)
        block = re.sub(r"`[^`]*`", "", block)
        block = re.sub(r"<[^>]+>", "", block)
        block = re.sub(r"\s+", " ", block).strip()
        if block:
            blocks.append(block)

    for line in markdown.splitlines():
        marker = re.match(r"^\s*(```+|~~~+)", line)
        if marker:
            flush()
            token = marker.group(1)[0]
            fence = None if fence == token else token
            continue
        if fence:
            continue
        if not line.strip():
            flush()
            continue
        if re.match(r"^\s*(?:#{1,6}\s|[-*+]\s|\d+[.)]\s|\||>|!\[|<|\[!|\{\{|\}\})", line):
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
    if re.search(r"(?:TODO|FIXME|https?://|www\.|\{\{|\}\}|\[.*?\]\(|;\s*$)", text, re.I):
        return "markup_or_external_link"
    if re.search(r"(?:上文|下文|上一节|下一节|本章|本节|如下|见图|这个例子|接下来)", text):
        return "context_dependent"
    if len(re.findall(r"[\u3400-\u9fff]", text)) / max(1, len(text)) < .62:
        return "low_chinese_ratio"
    if len(re.findall(r"[。！？]", text)) < 2 or not re.search(r"[。！？]$", text):
        return "incomplete_sentence"
    if re.search(r"的的|了了|。。|，，", text) or len(set(re.findall(r".{4}", text))) < 4:
        return "obvious_wording_defect"
    return None


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit("usage: acquire_rust_by_example_cn_validation.py PROJECT_ROOT ZIP_PATH")
    project = Path(sys.argv[1]).resolve()
    archive = Path(sys.argv[2]).resolve()
    cycle = project / "data/petlm/experiments/foundation-chinese-quality-cycle-r1"
    output = cycle / BATCH
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)

    root_name = f"rust-by-example-cn-{COMMIT}"
    with zipfile.ZipFile(archive) as zf:
        names = set(zf.namelist())
        required = {f"{root_name}/{path}" for path in FILES}
        required |= {f"{root_name}/{name}" for name in ("README.md", "LICENSE-MIT", "LICENSE-APACHE")}
        missing = sorted(required - names)
        if missing:
            raise RuntimeError(f"archive missing files: {missing[:3]}")
        archive_digest = zip_digest(archive)
        extraction = output / "raw"
        extraction.mkdir()
        receipts = {}
        for rel in ["README.md", "LICENSE-MIT", "LICENSE-APACHE", *FILES]:
            data = zf.read(f"{root_name}/{rel}")
            path = extraction / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            receipt = {"archive": str(archive), "archive_sha256": archive_digest,
                       "repo": REPO, "commit": COMMIT, "path": rel,
                       "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data),
                       "retrieved_at_utc": datetime.now(timezone.utc).isoformat()}
            save(path.with_name(path.name + ".receipt.json"), receipt)
            receipts[rel] = receipt

    readme = (extraction / "README.md").read_text(encoding="utf-8")
    mit = (extraction / "LICENSE-MIT").read_text(encoding="utf-8")
    apache = (extraction / "LICENSE-APACHE").read_text(encoding="utf-8")
    if "授权协议" not in readme or "Apache 2.0" not in readme or "MIT" not in readme:
        raise RuntimeError("README does not establish the dual license")
    if "Permission is hereby granted" not in mit or "Apache License" not in apache:
        raise RuntimeError("license evidence is incomplete")

    partition = {"kind": "rust_by_example_cn_validation_partition_r1",
                 "status": "validation_role_fixed_before_text_download",
                 "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
                 "training_sources": [], "validation_sources": [REPO], "test_sources": [],
                 "source_group_rule": "This pinned Chinese translation is validation-only and cannot enter training.",
                 "source": {"repo": REPO, "commit": COMMIT, "role": "validation_only",
                            "license": LICENSE, "license_url": LICENSE_URL,
                            "attribution": ATTRIBUTION, "files": FILES,
                            "content_scope": "Chinese explanatory prose only; code, lists, links, tables and assets excluded."},
                 "training_started": False}
    partition_path = output / "source-partition-r1.json"
    save(partition_path, partition)
    selection = {"kind": "fixed_rust_by_example_cn_validation_selection_r1",
                 "fixed_at_utc": datetime.now(timezone.utc).isoformat(),
                 "source_partition_sha256": checksum(partition_path),
                 "archive": {"url": f"https://codeload.github.com/{REPO}/zip/{COMMIT}",
                             "sha256": archive_digest, "bytes": archive.stat().st_size},
                 "documents": [{"repo": REPO, "commit": COMMIT, "path": p,
                                "role": "validation_only", "source_group": REPO,
                                "license": LICENSE} for p in FILES]}
    selection_path = output / "source-selection-r1.json"
    save(selection_path, selection)
    evidence = {"kind": "rust_by_example_cn_license_evidence_r1",
                "status": "repository_readme_and_dual_license_verified",
                "interpretation": "The pinned repository README states that the Chinese and English Rust By Example are available under either Apache 2.0 or MIT. The extracted license texts are retained with archive and file hashes.",
                "partition_sha256": checksum(partition_path), "selection_sha256": checksum(selection_path),
                "archive_sha256": archive_digest, "files": {k: receipts[k] for k in ("README.md", "LICENSE-MIT", "LICENSE-APACHE")}}
    evidence_path = output / "license-evidence-manifest-r1.json"
    save(evidence_path, evidence)

    base = project / "data/petlm/prepared-chinese-v26r1-strict"
    token_dir = project / "data/petlm/tokens-chinese-v26r1-strict-24k"
    parent_meta = json.loads((base / "clean-index.meta.json").read_text(encoding="utf-8"))
    token_meta = json.loads((token_dir / "manifest.json").read_text(encoding="utf-8"))
    if checksum(base / "manifest.json") != parent_meta["snapshot_manifest_sha256"] or checksum(base / "clean-index.sqlite") != parent_meta["index_sha256"]:
        raise RuntimeError("parent index integrity check failed")
    if checksum(token_dir / "tokenizer.model") != token_meta["tokenizer_sha256"]:
        raise RuntimeError("tokenizer integrity check failed")
    tokenizer = spm.SentencePieceProcessor(model_proto=(token_dir / "tokenizer.model").read_bytes())

    history_files = [p for p in cycle.rglob("review.json") if p != output / "review.json"]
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

    db = sqlite3.connect((base / "clean-index.sqlite").resolve().as_uri() + "?mode=ro", uri=True)
    candidates, rejected = [], Counter()
    try:
        for rel in FILES:
            text = (extraction / rel).read_text(encoding="utf-8-sig")
            for block_index, block in enumerate(clean_blocks(text)):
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
                ids = tokenizer.encode(block)
                if tokenizer.unk_id() in ids or compact(tokenizer.decode(ids)) != compact(block):
                    rejected[f"tokenizer_roundtrip/{rel}"] += 1
                    continue
                candidates.append({"id": full, "source": REPO, "source_group": REPO,
                                   "text": block, "split": "validation",
                                   "split_group": f"{REPO}:{rel}", "source_path": rel,
                                   "origin": f"https://github.com/{REPO}/blob/{COMMIT}/{rel}",
                                   "history_url": f"https://github.com/{REPO}/commits/{COMMIT}/{rel}",
                                   "attribution": ATTRIBUTION, "license": LICENSE,
                                   "license_url": LICENSE_URL, "commit": COMMIT,
                                   "raw_sha256": receipts[rel]["sha256"], "block_index": block_index,
                                   "tokens_with_eos": len(ids) + 1, "human_review_status": "pending",
                                   "human_decision": None, "reviewer": None, "training_eligible": False})
    finally:
        db.close()

    selected, seen = [], set()
    # Stratify by file while keeping the review batch small enough for manual review.
    grouped = {}
    for row in candidates:
        if fingerprints(row["text"]) & seen:
            rejected["candidate_fingerprint_duplicate"] += 1
            continue
        grouped.setdefault(row["source_path"], []).append(row)
    while len(selected) < 18 and any(grouped.values()):
        for rel in FILES:
            if grouped.get(rel) and len(selected) < 18:
                row = grouped[rel].pop(0)
                selected.append(row)
                seen.update(fingerprints(row["text"]))
    for index, row in enumerate(selected, 1):
        row["inspection_label"] = f"RBE-CN-R1-{index:03d}"

    candidates_path = output / "validation-candidates.jsonl"
    candidates_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in selected) + "\n", encoding="utf-8")
    review_lines = ["# Rust By Example 中文独立验证候选审核批次 r1", "",
                    "用途仅限独立验证，不进入训练。固定提交及归档哈希；README 明示中文与英文内容采用 MIT 或 Apache-2.0 双许可。只保留说明正文，排除代码、列表、链接、表格和资源文件。",
                    f"已对父模型索引和 {historical_rows} 条历史明确审核样本做全文/前缀及指纹查重；以下候选仍须逐条人工审核。", ""]
    for row in selected:
        review_lines += [f"## {row['inspection_label']} · 独立验证", f"文件：{row['source_path']}",
                         f"来源：https://github.com/{REPO}/blob/{COMMIT}/{row['source_path']}",
                         f"提交历史：{row['history_url']}", f"署名：{ATTRIBUTION}",
                         f"许可：{LICENSE} · {LICENSE_URL}", "", row["text"], "",
                         "人工结论：待审核", "审核人：", "理由：", ""]
    (output / "review.md").write_text("\n".join(review_lines), encoding="utf-8")
    audit = {"status": "completed_with_rejections" if rejected else "complete_no_matches",
             "historical_review_files_checked": len(history_files),
             "historical_review_rows_checked": historical_rows,
             "candidate_rows_before_batch_cap": len(candidates),
             "selected_rows": len(selected),
             "selected_validation_tokens_with_eos": sum(r["tokens_with_eos"] for r in selected),
             "candidate_parent_overlap_rows_rejected": sum(v for k, v in rejected.items() if k.startswith("parent_full_prefix/")),
             "candidate_history_overlap_rows_rejected": sum(v for k, v in rejected.items() if k.startswith("historical_review_fingerprint/")),
             "rejected": dict(rejected)}
    save(output / "history-dedup-audit.json", audit)
    review = {"status": "pending_human_review", "scope": "Only displayed rows are reviewable; no unshown candidate is admitted.",
              "source_roles_fixed_before_sampling": True, "parent_full_prefix_check": "completed",
              "historical_review_fingerprint_check": "completed", "historical_review_files_checked": len(history_files),
              "historical_review_rows_checked": historical_rows, "rows": selected}
    save(output / "review.json", review)
    manifest = {"kind": "rust_by_example_cn_independent_validation_pilot_r1", "status": "pending_human_review",
                "source_partition_sha256": checksum(partition_path), "source_selection_sha256": checksum(selection_path),
                "license_evidence_sha256": checksum(evidence_path), "archive_sha256": archive_digest,
                "parent_manifest_sha256": checksum(base / "manifest.json"), "tokenizer_sha256": token_meta["tokenizer_sha256"],
                "source": {"repo": REPO, "commit": COMMIT, "role": "validation_only", "license": LICENSE},
                "documents": [{"path": p, "sha256": receipts[p]["sha256"], "bytes": receipts[p]["bytes"]} for p in FILES],
                "review_rows": len(selected), "candidate_validation_tokens_with_eos": sum(r["tokens_with_eos"] for r in selected),
                "history_dedup_audit": audit, "rejected": dict(rejected), "human_review_completed": False,
                "candidate_pool_admitted": False, "training_ready": False, "training_started": False,
                "sft_allowed": False, "limitations": ["Technical examples are not natural daily dialogue.",
                "Rows remain excluded until individually reviewed.", "This is not a frozen blind benchmark."]}
    save(output / "manifest.json", manifest)
    print(json.dumps({"status": "pending_human_review", "review_path": str(output / "review.md"),
                      "review_rows": len(selected), "candidate_validation_tokens_with_eos": sum(r["tokens_with_eos"] for r in selected),
                      "history_dedup_audit": audit, "training_started": False}, ensure_ascii=False))


if __name__ == "__main__":
    main()
