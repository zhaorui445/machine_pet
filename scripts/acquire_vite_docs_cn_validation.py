"""Screen a pinned Vite Chinese documentation snapshot for validation-only use."""
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil
import sqlite3
import sys
import zipfile

import sentencepiece as spm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from petlm.foundation_diagnostics import compact
from petlm.pretrain_increment import CARD, CN_ID, EMAIL, PHONE, PRIVATE_DETAIL, canonical_hashes
from petlm.run import checksum
from petlm.wikimedia_prose import fingerprints, normalize


REPO = "vitejs/docs-cn"
COMMIT = "c3dee1cd085bc83f67d9e0c4fcb395f6ac40b450"
UPSTREAM = "vitejs/vite"
UPSTREAM_COMMIT = "c7326770e1121733435e0527af972f387d64d344"
BATCH = "vite-docs-validation-r1"
LICENSE = "CC BY-NC-SA 4.0"
LICENSE_URL = "https://creativecommons.org/licenses/by-nc-sa/4.0/"
ATTRIBUTION = "Vite documentation contributors; translated by vitejs/docs-cn contributors"
FILES = ["guide/index.md", "guide/features.md", "guide/env-and-mode.md", "guide/why.md"]
ROOT_PREFIX = f"docs-cn-{COMMIT}"


def save(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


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
        fence_match = re.match(r"^\s*(```+|~~~+)", line)
        if fence_match:
            flush()
            marker = fence_match.group(1)[0]
            fence = None if fence == marker else marker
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
    if not 90 <= len(text) <= 1600:
        return "length"
    if any(pattern.search(text) for pattern in (PHONE, EMAIL, CN_ID, CARD, PRIVATE_DETAIL)):
        return "personal_or_contact_pattern"
    if re.search(r"(?:TODO|FIXME|https?://|www\.|\{\{|\}\}|\[.*?\]\()", text, re.I):
        return "markup_or_external_link"
    if re.search(r"[。！？][。！？]|\s{2,}|``|\b(?:undefined|null)\b", text):
        return "formatting_artifact"
    if len(re.findall(r"[\u3400-\u9fff]", text)) / max(1, len(text)) < .5:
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
        raise SystemExit("usage: acquire_vite_docs_cn_validation.py PROJECT_ROOT")
    project = Path(sys.argv[1]).resolve()
    cycle = project / "data/petlm/experiments/foundation-chinese-quality-cycle-r1"
    output = cycle / BATCH
    if output.exists():
        raise FileExistsError(output)
    archive = project / "data/petlm/raw/vite-docs-screening-r1/docs-cn-c3dee1cd.zip"
    if not archive.is_file():
        raise FileNotFoundError(archive)

    partition = {
        "kind": "vite_chinese_docs_validation_partition_r1",
        "status": "validation_role_fixed_before_selected_body_copy",
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "training_sources": [], "validation_sources": [REPO], "test_sources": [],
        "source_group_rule": "The Vite Chinese documentation repository is validation-only and cannot enter training.",
        "source": {"repo": REPO, "commit": COMMIT, "upstream_repo": UPSTREAM,
                   "upstream_commit": UPSTREAM_COMMIT, "role": "validation_only",
                   "license": LICENSE, "license_url": LICENSE_URL,
                   "attribution": ATTRIBUTION, "files": FILES,
                   "content_scope": "Selected Chinese guide prose only; exclude examples, code, navigation, links, third-party assets, and non-prose blocks."},
        "training_started": False,
        "acquisition_note": "A pinned full-source archive had already been downloaded for license and repository screening. This partition was fixed before selected file bodies were copied into the review batch.",
    }
    output.mkdir(parents=True)
    partition_path = output / "source-partition-r1.json"
    save(partition_path, partition)
    selection = {"kind": "fixed_vite_docs_cn_validation_selection_r1",
                 "fixed_at_utc": datetime.now(timezone.utc).isoformat(),
                 "source_partition_sha256": checksum(partition_path),
                 "archive_sha256": sha(archive.read_bytes()),
                 "documents": [{"repo": REPO, "commit": COMMIT, "path": p,
                                "role": "validation_only", "source_group": REPO,
                                "license": LICENSE} for p in FILES]}
    selection_path = output / "source-selection-r1.json"
    save(selection_path, selection)

    source_dir = project / "data/petlm/raw/vite-docs-screening-r1/docs-cn-extracted" / ROOT_PREFIX
    with zipfile.ZipFile(archive) as zf:
        names = set(zf.namelist())
        required = {f"{ROOT_PREFIX}/{p}" for p in ["README.md", "LICENSE", *FILES]}
        missing = sorted(required - names)
        if missing:
            raise RuntimeError(f"pinned archive is missing required files: {missing}")
        raw_dir = output / "raw"
        raw_dir.mkdir()
        file_receipts = {}
        for rel in ["README.md", "LICENSE", *FILES]:
            data = zf.read(f"{ROOT_PREFIX}/{rel}")
            path = raw_dir / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            file_receipts[rel] = {"archive_sha256": selection["archive_sha256"],
                                  "repo": REPO, "commit": COMMIT, "path": rel,
                                  "sha256": sha(data), "bytes": len(data)}

    readme = (raw_dir / "README.md").read_text(encoding="utf-8")
    license_text = (raw_dir / "LICENSE").read_text(encoding="utf-8")
    if "CC BY-NC-SA 4.0" not in readme or "Attribution-NonCommercial-ShareAlike 4.0 International" not in license_text:
        raise RuntimeError("README/LICENSE do not establish the expected CC BY-NC-SA terms")
    license_evidence = {"kind": "vite_docs_cn_license_evidence_r1",
        "status": "translation_readme_and_repository_license_agree_cc_by_nc_sa_4_0",
        "interpretation": "The Chinese documentation README identifies the work as CC BY-NC-SA 4.0 and says it translates the upstream Vite docs. Apply the more restrictive CC BY-NC-SA terms to selected Chinese text; noncommercial use only, attribution required, adaptations shared under the same terms. Exclude third-party material and assets.",
        "upstream_license_note": "The upstream vitejs/vite repository has an MIT LICENSE, but the Chinese translation repository separately states CC BY-NC-SA 4.0. This batch uses the more restrictive Chinese-repository terms.",
        "partition_sha256": checksum(partition_path), "selection_sha256": checksum(selection_path),
        "archive_sha256": selection["archive_sha256"], "files": file_receipts}
    save(output / "license-evidence-manifest-r1.json", license_evidence)

    base = project / "data/petlm/prepared-chinese-v26r1-strict"
    token_dir = project / "data/petlm/tokens-chinese-v26r1-strict-24k"
    parent_meta = json.loads((base / "clean-index.meta.json").read_text(encoding="utf-8"))
    if checksum(base / "manifest.json") != parent_meta["snapshot_manifest_sha256"] or checksum(base / "clean-index.sqlite") != parent_meta["index_sha256"]:
        raise RuntimeError("parent index integrity check failed")
    token_meta = json.loads((token_dir / "manifest.json").read_text(encoding="utf-8"))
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
        for row in prior.get("rows", []):
            if row.get("human_decision") in ("pass", "fail", "reject") and row.get("text"):
                historical.update(fingerprints(row["text"]))
                historical_rows += 1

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
                ids = tokenizer.encode(block)
                if tokenizer.unk_id() in ids or compact(tokenizer.decode(ids)) != compact(block):
                    rejected[f"tokenizer_roundtrip/{rel}"] += 1
                    continue
                candidates.append({"id": full, "source": REPO, "source_group": REPO,
                    "text": block, "split": "validation", "split_group": f"{REPO}:{rel}",
                    "source_path": rel, "origin": f"https://github.com/{REPO}/blob/{COMMIT}/{rel}",
                    "history_url": f"https://github.com/{REPO}/commits/{COMMIT}/{rel}",
                    "attribution": ATTRIBUTION, "license": LICENSE, "license_url": LICENSE_URL,
                    "commit": COMMIT, "upstream_commit": UPSTREAM_COMMIT,
                    "raw_sha256": file_receipts[rel]["sha256"], "block_index": index,
                    "tokens_with_eos": len(ids) + 1, "human_review_status": "pending",
                    "human_decision": None, "reviewer": None, "training_eligible": False})
    finally:
        db.close()

    selected, seen = [], set()
    by_file = {}
    for row in candidates:
        if fingerprints(row["text"]) & seen:
            rejected["candidate_fingerprint_duplicate"] += 1
            continue
        by_file.setdefault(row["source_path"], []).append(row)
        seen.update(fingerprints(row["text"]))
    while len(selected) < 16 and any(by_file.values()):
        for rel in FILES:
            if by_file.get(rel) and len(selected) < 16:
                selected.append(by_file[rel].pop(0))
    for i, row in enumerate(selected, 1):
        row["inspection_label"] = f"VITE-CN-R1-{i:03d}"

    review = {"status": "pending_human_review" if len(selected) >= 8 else "screening_failed_insufficient_quality_volume",
        "scope": "Only displayed rows are reviewable; no unshown candidate is admitted.",
        "source_roles_fixed_before_selected_body_copy": True,
        "parent_full_prefix_check": "completed", "historical_review_fingerprint_check": "completed",
        "historical_review_files_checked": len(history_files),
        "historical_review_rows_checked": historical_rows, "rows": selected}
    save(output / "review.json", review)
    lines = ["# Vite 中文文档独立验证候选筛查 r1", "",
        "用途仅限独立验证，不进入训练。固定版本及归档哈希。中文文档 README 明示 CC BY-NC-SA 4.0；仅限非商业使用，须署名并按相同方式共享。Vite 上游仓库许可证为 MIT，但本批按中文翻译仓库更严格的许可处理。图片、代码、链接、导航及第三方内容排除。",
        f"父模型索引和 {historical_rows} 条有明确人工结论的历史文本已查重。每条仍需人工审核；如果项目用于商业用途，不得使用本批文本。", ""]
    for row in selected:
        lines += [f"## {row['inspection_label']} · 独立验证", f"文件：{row['source_path']}",
            f"来源：{row['origin']}", f"作者历史：{row['history_url']}",
            f"署名：{ATTRIBUTION}", f"许可：{LICENSE} · {LICENSE_URL}", "", row["text"], "",
            "人工结论：待审核", "审核人：", "理由：", ""]
    (output / "review.md").write_text("\n".join(lines), encoding="utf-8")
    audit = {"status": "completed", "historical_review_files_checked": len(history_files),
        "historical_review_rows_checked": historical_rows, "candidate_rows_before_batch_cap": len(candidates),
        "selected_rows": len(selected), "selected_validation_tokens_with_eos": sum(x["tokens_with_eos"] for x in selected),
        "candidate_parent_overlap_rows_rejected": sum(v for k, v in rejected.items() if k.startswith("parent_full_prefix/")),
        "candidate_history_overlap_rows_rejected": sum(v for k, v in rejected.items() if k.startswith("historical_review_fingerprint/")),
        "rejected": dict(rejected)}
    save(output / "history-dedup-audit.json", audit)
    save(output / "manifest.json", {"kind": "vite_docs_cn_validation_pilot_r1", "status": review["status"],
        "source_partition_sha256": checksum(partition_path), "source_selection_sha256": checksum(selection_path),
        "license_evidence_sha256": checksum(output / "license-evidence-manifest-r1.json"),
        "archive_sha256": selection["archive_sha256"], "parent_manifest_sha256": checksum(base / "manifest.json"),
        "tokenizer_sha256": token_meta["tokenizer_sha256"],
        "source": {"repo": REPO, "commit": COMMIT, "upstream_repo": UPSTREAM,
                   "upstream_commit": UPSTREAM_COMMIT, "role": "validation_only", "license": LICENSE},
        "documents": [file_receipts[k] for k in ["README.md", "LICENSE", *FILES]],
        "review_rows": len(selected), "candidate_validation_tokens_with_eos": sum(x["tokens_with_eos"] for x in selected),
        "history_dedup_audit": audit, "rejected": dict(rejected), "human_review_completed": False,
        "candidate_pool_admitted": False, "training_ready": False, "training_started": False,
        "sft_allowed": False, "limitations": ["Technical documentation is not natural daily dialogue.",
        "CC BY-NC-SA 4.0 prohibits commercial use of this material.", "Rows remain excluded until individually reviewed."]})
    print(json.dumps({"status": review["status"], "review_path": str(output / "review.md"),
        "review_rows": len(selected), "tokens": sum(x["tokens_with_eos"] for x in selected),
        "audit": audit, "training_started": False}, ensure_ascii=False))


if __name__ == "__main__":
    main()
