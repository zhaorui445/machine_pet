"""Screen a pinned CC BY 4.0 Chinese beginner guide as validation-only text."""
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import sys
from urllib.parse import quote
from urllib.request import Request, urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import sentencepiece as spm
from petlm.foundation_diagnostics import compact
from petlm.pretrain_increment import canonical_hashes, PHONE, EMAIL, CN_ID, CARD, PRIVATE_DETAIL
from petlm.run import checksum
from petlm.wikimedia_prose import fingerprints, normalize
from acquire_javaguide_validation import clean_blocks

REPO = "1em0ntea/macos-for-beginners"
COMMIT = "f1193f89d202ba091172f6dda49226f46449ae4a"
LICENSE = "CC-BY-4.0"
LICENSE_URL = "https://creativecommons.org/licenses/by/4.0/"
ATTRIBUTION = "1em0ntea, 第一次用 Mac：写给 macOS 新手的入门教程"
BATCH = "macos-beginner-validation-r1"
FILES = [
    "docs/01-first-steps.md",
    "docs/02-desktop-and-apps.md",
    "docs/03-keyboard-and-trackpad.md",
    "docs/04-finder-and-files.md",
    "docs/06-windows-and-multitasking.md",
    "docs/07-everyday-work.md",
    "docs/08-settings-and-privacy.md",
    "docs/09-backup-and-icloud.md",
    "docs/10-troubleshooting.md",
    "docs/shortcuts.md",
    "docs/windows-to-mac.md",
]
MAX_ROWS = 24
CONTENT = re.compile(r"(?:自杀|自残|自伤|处方|服药|诊断|感染|癌症|赌博|博彩|枪支|爆炸物|色情|个人邮箱|手机号|身份证号)")
THIRD_PARTY = re.compile(r"(?:摘自|引自|原文|转载|来源：|参考资料|数据来自|苹果官方支持页面|Apple Support)")
END = re.compile(r"[。！？!?][”’」』）)\"]*$")


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def save(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def fetch(url: str):
    request = Request(url, headers={"User-Agent": "PetLMResearch/1.0 (pinned CC BY 4.0 validation screening)"})
    with urlopen(request, timeout=45) as response:
        data = response.read()
        receipt = {"url": url, "final_url": response.geturl(), "http_status": response.status,
                   "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
                   "bytes": len(data), "sha256": digest(data)}
    if receipt["http_status"] != 200:
        raise RuntimeError(f"unexpected HTTP response for {url}: {receipt['http_status']}")
    return data, receipt


def quality_reason(text: str):
    if not 100 <= len(text) <= 1800:
        return "length"
    if any(p.search(text) for p in (PHONE, EMAIL, CN_ID, CARD, PRIVATE_DETAIL)):
        return "personal_or_contact_pattern"
    if CONTENT.search(text) or THIRD_PARTY.search(text):
        return "sensitive_or_third_party_context"
    if re.search(r"https?://|www\.|\{\{|\}\}|undefined|null|\ufffd", text, re.I):
        return "markup_or_external_reference"
    norm = compact(text)
    if len(re.findall(r"[\u3400-\u9fff]", norm)) / max(1, len(norm)) < .62:
        return "low_chinese_ratio"
    if len(re.findall(r"[。！？!?]", text)) < 2 or not END.search(text):
        return "incomplete_prose"
    if re.search(r"(?:的的|了了|。。|，，|,,|\.\.)", text):
        return "obvious_text_defect"
    if re.search(r"(?:请参阅|参见上文|见上文|如图|如下图|本章|本节|下一步如下)", text):
        return "context_dependent"
    return None


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: acquire_macos_beginner_validation_r1.py PROJECT_ROOT")
    project = Path(sys.argv[1]).resolve()
    cycle = project / "data/petlm/experiments/foundation-chinese-quality-cycle-r1"
    output = cycle / BATCH
    if (output / "manifest.json").exists():
        raise FileExistsError(output / "manifest.json")
    output.mkdir(parents=True, exist_ok=True)

    partition = {"kind": "macos_beginner_validation_partition_r1",
        "status": "validation_role_and_files_fixed_before_body_fetch",
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "training_sources": [], "validation_sources": [REPO], "test_sources": [],
        "source_group_rule": "The repository and author group are validation-only; selected text cannot enter training.",
        "source": {"repo": REPO, "commit": COMMIT, "role": "validation_only", "license": LICENSE,
            "license_url": LICENSE_URL, "attribution": ATTRIBUTION, "files": FILES,
            "scope": "Original Chinese prose for beginner Mac use and daily tasks; exclude reference pages, lists, tables, images, code, external quotations, and third-party materials."},
        "training_started": False}
    partition_path = output / "source-partition-r1.json"
    save(partition_path, partition)
    selection = {"kind": "fixed_macos_beginner_validation_selection_r1",
        "fixed_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_partition_sha256": checksum(partition_path),
        "documents": [{"repo": REPO, "commit": COMMIT, "path": path,
            "role": "validation_only", "source_group": REPO, "license": LICENSE} for path in FILES]}
    selection_path = output / "source-selection-r1.json"
    save(selection_path, selection)

    evidence_dir = output / "license-evidence"
    evidence_dir.mkdir(exist_ok=True)
    receipts = {}
    base_url = f"https://raw.githubusercontent.com/{REPO}/{COMMIT}"
    for name in ("LICENSE", "README.md", "CONTRIBUTING.md"):
        data, receipt = fetch(f"{base_url}/{name}")
        (evidence_dir / name).write_bytes(data)
        save(evidence_dir / f"{name}.receipt.json", receipt)
        receipts[name] = receipt
    license_text = (evidence_dir / "LICENSE").read_text(encoding="utf-8", errors="replace")
    readme = (evidence_dir / "README.md").read_text(encoding="utf-8", errors="replace")
    contributing = (evidence_dir / "CONTRIBUTING.md").read_text(encoding="utf-8", errors="replace")
    if "Attribution 4.0 International" not in license_text:
        raise RuntimeError("Pinned LICENSE does not establish CC BY 4.0")
    if "第一次用 Mac" not in readme or "中文教程写给第一次使用 Mac 的人" not in readme:
        raise RuntimeError("Pinned README does not establish the Chinese guide identity and scope")
    save(output / "license-evidence-manifest-r1.json", {
        "kind": "macos_beginner_cc_by_4_0_evidence_r1",
        "status": "pinned_root_license_and_original_guide_scope_verified",
        "interpretation": "Pinned root LICENSE states CC BY 4.0. README identifies this as an original Chinese beginner guide. CONTRIBUTING is retained as additional source provenance. Exclude embedded third-party materials and citations; preserve attribution and license URL.",
        "contributing_sha256": receipts["CONTRIBUTING.md"]["sha256"],
        "partition_sha256": checksum(partition_path), "selection_sha256": checksum(selection_path), "files": receipts})

    raw_dir = output / "raw"
    downloaded = []
    for path in FILES:
        data, receipt = fetch(f"{base_url}/{quote(path, safe='/')}")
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
    historical, history_rows = set(), 0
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
                historical.update(fingerprints(row["text"]))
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
                if not reason:
                    reason = quality_reason_custom(block)
                if reason:
                    rejected[f"{reason}/{doc['path']}"] += 1
                    continue
                full, prefix = canonical_hashes(block)
                if db.execute("SELECT 1 FROM hashes WHERE full=? OR prefix=? LIMIT 1", (full, prefix)).fetchone():
                    rejected[f"parent_full_prefix/{doc['path']}"] += 1
                    continue
                if fingerprints(block) & historical:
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
        row["inspection_label"] = f"MAC-ZH-R1-{index:03d}"

    status = "pending_human_review" if len(rows) >= 8 else "screened_out_insufficient_quality_volume"
    review = {"status": status, "scope": "Only displayed rows are reviewable; no unshown candidate is admitted.",
        "source_roles_fixed_before_body_fetch": True, "parent_full_prefix_check": "completed",
        "historical_fingerprint_check": "completed", "historical_review_files_checked": len(history_files),
        "historical_review_rows_checked": history_rows, "rows": rows}
    save(output / "review.json", review)
    lines = ["# 第一次用 Mac 中文独立验证候选审核批次 r1", "",
        "仅用于独立验证，不进入训练。来源为固定提交的中文入门教程仓库；根 LICENSE 为 CC BY 4.0，README 说明教程面向第一次使用 Mac 的读者。只抽取原始中文讲解段落；操作清单、表格、代码、截图说明、参考资料及第三方内容排除。",
        f"已对父模型索引及 {history_rows} 条历史审核文本筛查重复。请逐条检查自然度、步骤上下文、隐私风险及是否残留外部引用。", ""]
    for row in rows:
        lines += [f"## {row['inspection_label']} · 独立验证", f"文件：{row['source_path']}",
            f"来源：{row['origin']}", f"提交历史：{row['history_url']}", f"署名：{ATTRIBUTION}",
            f"许可：{LICENSE} · {LICENSE_URL}", "", row["text"], "",
            "人工结论：待审核", "审核人：", "理由：", ""]
    (output / "review.md").write_text("\n".join(lines), encoding="utf-8")

    audit = {"status": "completed", "parent_full_prefix_overlap_rows": sum(v for k, v in rejected.items() if k.startswith("parent_full_prefix/")),
        "historical_review_files_checked": len(history_files), "historical_review_rows_checked": history_rows,
        "historical_fingerprint_overlap_rows": sum(v for k, v in rejected.items() if k.startswith("historical_review_fingerprint/")),
        "candidate_rows_before_cap": len(candidates), "selected_rows": len(rows),
        "selected_validation_tokens_with_eos": sum(row["tokens_with_eos"] for row in rows), "rejected": dict(rejected)}
    save(output / "history-dedup-audit.json", audit)
    manifest = {"kind": "macos_beginner_independent_validation_pilot_r1", "status": status,
        "source": {"repo": REPO, "commit": COMMIT, "role": "validation_only", "license": LICENSE},
        "documents": downloaded, "source_partition_sha256": checksum(partition_path),
        "source_selection_sha256": checksum(selection_path),
        "license_evidence_sha256": checksum(output / "license-evidence-manifest-r1.json"),
        "parent_manifest_sha256": checksum(base / "manifest.json"), "tokenizer_sha256": tokenizer_meta["tokenizer_sha256"],
        "review_rows": len(rows), "candidate_validation_tokens_with_eos": audit["selected_validation_tokens_with_eos"],
        "history_dedup_audit": audit, "human_review_completed": False, "candidate_pool_admitted": False,
        "training_ready": False, "training_started": False, "sft_allowed": False,
        "limitations": ["This source is a single-author practical computer-use guide, not dialogue.",
            "Some operating-system behavior may change over time and needs human review.",
            "Only individually approved displayed rows may count toward validation totals."]}
    save(output / "manifest.json", manifest)
    print(json.dumps({"status": status, "review_path": str(output / "review.md"), "rows": len(rows),
        "tokens": audit["selected_validation_tokens_with_eos"], "audit": audit, "training_started": False}, ensure_ascii=False))


def quality_reason_custom(text: str):
    if CONTENT.search(text) or THIRD_PARTY.search(text):
        return "sensitive_or_third_party_context"
    if re.search(r"https?://|www\.|\{\{|\}\}|\ufffd", text, re.I):
        return "markup_or_external_reference"
    if re.search(r"(?:的的|了了|。。|，，|,,|\.\.)", text):
        return "obvious_text_defect"
    if re.search(r"(?:如下图|见下表|本节|本章|参考链接|如需进一步了解)", text):
        return "context_dependent_or_reference"
    return None


if __name__ == "__main__":
    main()
