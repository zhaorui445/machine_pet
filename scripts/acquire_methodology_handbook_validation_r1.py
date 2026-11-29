"""Screen a pinned CC BY 4.0 Chinese handbook as validation-only material."""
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
import sentencepiece as spm
from petlm.foundation_diagnostics import compact
from petlm.pretrain_increment import canonical_hashes, PHONE, EMAIL, CN_ID, CARD, PRIVATE_DETAIL
from petlm.run import checksum
from petlm.wikimedia_prose import fingerprints, normalize

REPO = "redamancy231-create/methodology-handbook"
COMMIT = "8bc72cdfb87fa65cbb65557fb603364aeaffa78c"
FILE = "方法论与经验教训手册.md"
LICENSE = "CC-BY-4.0"
LICENSE_URL = "https://creativecommons.org/licenses/by/4.0/"
ATTRIBUTION = "Acerolaorion, 方法论与经验教训手册 contributors"
BATCH = "methodology-handbook-validation-r1c"
MAX_ROWS = 16
END = re.compile(r"[。！？!?][”’」』）)\"]*$")
PERSONAL = re.compile(r"(?:自杀|自残|自伤|处方|服药|诊断|感染|癌症|赌博|博彩|枪支|爆炸物|色情|住址|身份证|微信号)")
THIRD_PARTY = re.compile(r"(?:改编自|摘自|原文|原作者|版权方|产品数据仅为|示例数据|假设为|合成数据)")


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


def blocks(markdown: str):
    result = []
    for section in re.split(r"(?m)^---\s*$", markdown):
        lines = [line.strip() for line in section.splitlines()]
        title_index = next((i for i, line in enumerate(lines)
            if line.startswith("**") and re.search(r"20\d{2}-\d{2}-\d{2}", line)), None)
        if title_index is None:
            continue
        title = re.sub(r"\*\*|__|`", "", lines[title_index]).strip()
        body = next((line for line in lines[title_index + 1:]
            if line and not line.startswith((">", "分类：", "分类:", "-", "*", "#"))), "")
        if not body:
            continue
        block = title + "\n" + body
        block = re.sub(r"<!--.*?-->", " ", block)
        block = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", block)
        block = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", block)
        block = re.sub(r"`([^`]*)`", r"\1", block)
        block = re.sub(r"\*\*([^*]+)\*\*|__([^_]+)__", r"\1\2", block)
        block = re.sub(r"\s+", " ", block).strip()
        result.append(block)
    return result


def quality_reason(text: str):
    if not 70 <= len(text) <= 1800:
        return "length"
    if any(p.search(text) for p in (PHONE, EMAIL, CN_ID, CARD, PRIVATE_DETAIL)):
        return "personal_or_contact_pattern"
    if PERSONAL.search(text) or THIRD_PARTY.search(text):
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
    if re.match(r"^(?:因此|此外|然而|不过|但是|上述|如上|本节|本章|接下来|以上)", text):
        return "context_dependent"
    return None


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: acquire_methodology_handbook_validation_r1.py PROJECT_ROOT")
    project = Path(sys.argv[1]).resolve()
    cycle = project / "data/petlm/experiments/foundation-chinese-quality-cycle-r1"
    output = cycle / BATCH
    if (output / "manifest.json").exists():
        raise FileExistsError(output / "manifest.json")
    output.mkdir(parents=True, exist_ok=True)

    # The source group and exact file are frozen before downloading the body.
    partition = {"kind": "methodology_handbook_validation_partition_r1",
        "status": "validation_role_and_file_fixed_before_body_fetch",
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "training_sources": [], "validation_sources": [REPO], "test_sources": [],
        "source_group_rule": "The whole repository and author group is validation-only; no selected content may enter training.",
        "source": {"repo": REPO, "commit": COMMIT, "role": "validation_only", "license": LICENSE,
                   "license_url": LICENSE_URL, "attribution": ATTRIBUTION, "files": [FILE],
                   "scope": "Original simplified-Chinese handbook prose only; exclude README, code, tables, lists, images, and third-party quotations."},
        "training_started": False}
    partition_path = output / "source-partition-r1.json"
    save(partition_path, partition)
    selection = {"kind": "fixed_methodology_handbook_validation_selection_r1",
        "fixed_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_partition_sha256": checksum(partition_path),
        "documents": [{"repo": REPO, "commit": COMMIT, "path": FILE,
                       "role": "validation_only", "source_group": REPO, "license": LICENSE}]}
    selection_path = output / "source-selection-r1.json"
    save(selection_path, selection)

    evidence_dir = output / "license-evidence"
    evidence_dir.mkdir(exist_ok=True)
    receipts = {}
    for label, path in (("LICENSE", "LICENSE"), ("README.md", "README.md"), ("CITATION.cff", "CITATION.cff")):
        data, receipt = fetch(f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/{path}")
        (evidence_dir / label).write_bytes(data)
        save(evidence_dir / f"{label}.receipt.json", receipt)
        receipts[label] = receipt
    license_text = (evidence_dir / "LICENSE").read_text(encoding="utf-8", errors="replace")
    readme = (evidence_dir / "README.md").read_text(encoding="utf-8", errors="replace")
    citation = (evidence_dir / "CITATION.cff").read_text(encoding="utf-8", errors="replace")
    if "CC BY 4.0" not in license_text and "Attribution 4.0 International" not in license_text:
        raise RuntimeError("Pinned LICENSE does not establish CC BY 4.0")
    if "Acerolaorion" not in readme or "方法论与经验教训手册" not in readme or "Acerolaorion" not in citation:
        raise RuntimeError("Pinned README/CITATION do not establish source identity and attribution")
    save(output / "license-evidence-manifest-r1.json", {
        "kind": "methodology_handbook_cc_by_4_0_evidence_r1",
        "status": "pinned_repository_license_and_attribution_verified",
        "interpretation": "Pinned root LICENSE states CC BY 4.0; README and CITATION identify the handbook and author. Only the original Chinese Markdown prose is considered; embedded third-party quotations and non-text assets are excluded.",
        "partition_sha256": checksum(partition_path), "selection_sha256": checksum(selection_path), "files": receipts})

    body, receipt = fetch(f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/{quote(FILE, safe='/')}")
    raw_dir = output / "raw"
    raw_dir.mkdir(exist_ok=True)
    body_path = raw_dir / FILE
    body_path.write_bytes(body)
    save(body_path.with_suffix(".md.receipt.json"), receipt)

    base = project / "data/petlm/prepared-chinese-v26r1-strict"
    token_dir = project / "data/petlm/tokens-chinese-v26r1-strict-24k"
    parent_meta = json.loads((base / "clean-index.meta.json").read_text(encoding="utf-8"))
    if checksum(base / "manifest.json") != parent_meta["snapshot_manifest_sha256"] or checksum(base / "clean-index.sqlite") != parent_meta["index_sha256"]:
        raise RuntimeError("Parent corpus index integrity check failed")
    token_meta = json.loads((token_dir / "manifest.json").read_text(encoding="utf-8"))
    if checksum(token_dir / "tokenizer.model") != token_meta["tokenizer_sha256"]:
        raise RuntimeError("Tokenizer integrity check failed")
    tokenizer = spm.SentencePieceProcessor(model_proto=(token_dir / "tokenizer.model").read_bytes())

    history_files = [p for p in cycle.rglob("review.json") if p != output / "review.json"]
    history = set()
    history_rows = 0
    for path in history_files:
        try:
            previous = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        for row in previous.get("rows", []):
            if isinstance(row, dict) and isinstance(row.get("text"), str):
                history.update(fingerprints(row["text"]))
                history_rows += 1

    rejected, candidates = Counter(), []
    db = sqlite3.connect((base / "clean-index.sqlite").resolve().as_uri() + "?mode=ro", uri=True)
    try:
        for index, block in enumerate(blocks(body.decode("utf-8-sig"))):
            block = normalize(block)
            reason = quality_reason(block)
            if reason:
                rejected[reason] += 1
                continue
            full, prefix = canonical_hashes(block)
            if db.execute("SELECT 1 FROM hashes WHERE full=? OR prefix=? LIMIT 1", (full, prefix)).fetchone():
                rejected["parent_full_prefix"] += 1
                continue
            if fingerprints(block) & history:
                rejected["historical_review_fingerprint"] += 1
                continue
            ids = tokenizer.encode(block)
            if tokenizer.unk_id() in ids or compact(tokenizer.decode(ids)) != compact(block):
                rejected["tokenizer_roundtrip"] += 1
                continue
            candidates.append({"id": full, "source": REPO, "source_group": REPO, "text": block,
                "split": "validation", "split_group": f"{REPO}:{FILE}", "source_path": FILE,
                "origin": f"https://github.com/{REPO}/blob/{COMMIT}/{FILE}",
                "history_url": f"https://github.com/{REPO}/commits/{COMMIT}/{FILE}",
                "attribution": ATTRIBUTION, "license": LICENSE, "license_url": LICENSE_URL,
                "commit": COMMIT, "raw_sha256": receipt["sha256"], "block_index": index,
                "tokens_with_eos": len(ids) + 1, "human_review_status": "pending",
                "human_decision": None, "training_eligible": False})
    finally:
        db.close()

    rows, seen = [], set()
    for row in candidates:
        fp = fingerprints(row["text"])
        if fp & seen:
            rejected["candidate_fingerprint_duplicate"] += 1
            continue
        seen.update(fp)
        rows.append(row)
        if len(rows) >= MAX_ROWS:
            break
    for i, row in enumerate(rows, 1):
        row["inspection_label"] = f"MHB-ZH-R1-{i:03d}"
    status = "pending_human_review" if len(rows) >= 6 else "screened_out_insufficient_quality_volume"
    review = {"status": status, "scope": "Only displayed rows are reviewable; no unshown content is admitted.",
        "source_roles_fixed_before_body_fetch": True, "parent_full_prefix_check": "completed",
        "historical_fingerprint_check": "completed", "historical_review_files_checked": len(history_files),
        "historical_review_rows_checked": history_rows, "rows": rows}
    save(output / "review.json", review)
    lines = ["# 方法论与经验教训手册中文独立验证候选审核批次 r1", "",
        "仅用于独立验证，不进入训练。来源为固定提交的作者维护仓库；根 LICENSE 为 CC BY 4.0，README 与 CITATION 标明作者及作品。仅保留原创简体中文正文；代码、表格、列表、图片与第三方引用不纳入。", 
        f"已与父模型索引及 {len(history_files)} 份历史审核表中的 {history_rows} 条文本进行排重。候选仍须逐条审核自然度、上下文、事实边界、隐私与归属。", ""]
    for row in rows:
        lines += [f"## {row['inspection_label']} · 独立验证", f"来源：{row['origin']}",
            f"提交历史：{row['history_url']}", f"署名：{ATTRIBUTION}",
            f"许可：{LICENSE} · {LICENSE_URL}", "", row["text"], "",
            "人工结论：待审核", "审核人：", "理由：", ""]
    (output / "review.md").write_text("\n".join(lines), encoding="utf-8")

    audit = {"status": "completed", "parent_full_prefix_overlap_rows": sum(v for k, v in rejected.items() if k == "parent_full_prefix"),
        "historical_review_files_checked": len(history_files), "historical_review_rows_checked": history_rows,
        "historical_fingerprint_overlap_rows": sum(v for k, v in rejected.items() if k == "historical_review_fingerprint"),
        "candidate_rows_before_cap": len(candidates), "selected_rows": len(rows),
        "selected_validation_tokens_with_eos": sum(r["tokens_with_eos"] for r in rows), "rejected": dict(rejected)}
    save(output / "history-dedup-audit.json", audit)
    manifest = {"kind": "methodology_handbook_independent_validation_pilot_r1", "status": status,
        "source": {"repo": REPO, "commit": COMMIT, "role": "validation_only", "license": LICENSE},
        "source_partition_sha256": checksum(partition_path), "source_selection_sha256": checksum(selection_path),
        "license_evidence_sha256": checksum(output / "license-evidence-manifest-r1.json"),
        "parent_manifest_sha256": checksum(base / "manifest.json"), "tokenizer_sha256": token_meta["tokenizer_sha256"],
        "body_sha256": receipt["sha256"], "review_rows": len(rows),
        "candidate_validation_tokens_with_eos": audit["selected_validation_tokens_with_eos"],
        "history_dedup_audit": audit, "human_review_completed": False, "candidate_pool_admitted": False,
        "training_ready": False, "training_started": False, "sft_allowed": False,
        "limitations": ["Single author-published handbook; anecdotal lessons are not general empirical findings.",
            "Technical/AI-workflow content is not a substitute for everyday conversational validation.",
            "Only individually approved displayed rows may be counted."]}
    save(output / "manifest.json", manifest)
    print(json.dumps({"status": status, "review_path": str(output / "review.md"),
        "rows": len(rows), "tokens": audit["selected_validation_tokens_with_eos"],
        "audit": audit, "training_started": False}, ensure_ascii=False))


if __name__ == "__main__":
    main()
