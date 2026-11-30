"""Screen an attributed Chinese essay from the XiangShan docs repository."""
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import sys
import time
from urllib.error import URLError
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

REPO = "OpenXiangShan/XiangShan-doc"
COMMIT = "27a8b5cb314f6acca950f215431e35247e59c40c"
FILE = "articles/我心中的“创新”——为香山技术研讨专栏之首篇.md"
LICENSE = "CC-BY-4.0"
LICENSE_URL = "https://creativecommons.org/licenses/by/4.0/"
ATTRIBUTION = "包云岗，《我心中的“创新”——为香山技术研讨专栏之首篇》，香山文档项目"
BATCH = "xiangshan-innovation-validation-r1d"
MAX_ROWS = 12
EXCLUDED = re.compile(r"(?:“[^”]{24,}”|\"[^\"]{24,}\")|https?://|www\.|\[[^\]]+\]\([^)]*\)|\b(?:TODO|FIXME)\b", re.I)
END = re.compile(r"[。！？!?][”’」』）)\"]*$")


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def save(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def fetch(url: str):
    request = Request(url, headers={"User-Agent": "PetLMResearch/1.0 (pinned CC BY 4.0 validation screening)"})
    last_error = None
    for attempt in range(4):
        try:
            with urlopen(request, timeout=45) as response:
                data = response.read()
                receipt = {"url": url, "final_url": response.geturl(), "http_status": response.status,
                           "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
                           "bytes": len(data), "sha256": digest(data)}
            break
        except (URLError, TimeoutError, ConnectionError) as error:
            last_error = error
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)
    else:
        raise RuntimeError(f"Unable to fetch {url}: {last_error}")
    if receipt["http_status"] != 200:
        raise RuntimeError(f"unexpected HTTP response for {url}: {receipt['http_status']}")
    return data, receipt


def quality_reason(text: str):
    if not 100 <= len(text) <= 2200:
        return "length"
    if any(p.search(text) for p in (PHONE, EMAIL, CN_ID, CARD, PRIVATE_DETAIL)):
        return "personal_or_contact_pattern"
    if EXCLUDED.search(text):
        return "quotation_or_external_reference"
    if re.search(r"\ufffd|(?:的的|了了|。。|，，|,,|\.\.)", text):
        return "formatting_or_text_defect"
    norm = compact(text)
    if len(re.findall(r"[\u3400-\u9fff]", norm)) / max(1, len(norm)) < .68:
        return "low_chinese_ratio"
    if len(re.findall(r"[。！？!?]", text)) < 2 or not END.search(text):
        return "incomplete_prose"
    if re.match(r"^(?:因此|此外|然而|不过|但是|上述|如上|本节|本章|接下来|以上)", text):
        return "context_dependent"
    return None


def article_blocks(markdown: str, rejected: Counter):
    sections = re.split(r"(?m)^\*\*[^*\n]+\*\*\s*$", markdown)
    result = []
    for section in sections:
        paragraphs = []
        for raw in re.split(r"\n\s*\n+", section):
            raw = raw.strip()
            if not raw or raw.startswith(("#", ">", "- ", "* ", "![", "**作者")):
                continue
            cleaned = list(clean_blocks(raw))
            if not cleaned:
                continue
            paragraph = normalize(cleaned[0])
            reason = quality_reason(paragraph)
            if reason == "length":
                reason = None
            if reason:
                rejected[f"paragraph/{reason}"] += 1
                paragraphs.append(None)
            else:
                paragraphs.append(paragraph)

        run = []
        for paragraph in paragraphs + [None]:
            if paragraph is None:
                if run:
                    block = " ".join(run)
                    if quality_reason(block) is None:
                        result.append(block)
                    else:
                        rejected[f"group/{quality_reason(block)}"] += 1
                    run = []
                continue
            proposed = " ".join(run + [paragraph])
            if run and len(proposed) > 1800:
                block = " ".join(run)
                if quality_reason(block) is None:
                    result.append(block)
                else:
                    rejected[f"group/{quality_reason(block)}"] += 1
                run = [paragraph]
            else:
                run.append(paragraph)
    return result


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: acquire_xiangshan_innovation_validation_r1.py PROJECT_ROOT")
    project = Path(sys.argv[1]).resolve()
    cycle = project / "data/petlm/experiments/foundation-chinese-quality-cycle-r1"
    output = cycle / BATCH
    if (output / "manifest.json").exists():
        raise FileExistsError(output / "manifest.json")
    output.mkdir(parents=True, exist_ok=True)

    partition = {"kind": "xiangshan_innovation_validation_partition_r1",
        "status": "validation_role_and_exact_file_fixed_before_body_fetch",
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "training_sources": [], "validation_sources": [REPO], "test_sources": [],
        "source_group_rule": "The entire XiangShan docs repository and contributor group is validation-only.",
        "source": {"repo": REPO, "commit": COMMIT, "role": "validation_only", "license": LICENSE,
            "license_url": LICENSE_URL, "attribution": ATTRIBUTION, "files": [FILE],
            "scope": "The named author's original Chinese essay only. Exclude quotations, external references, and third-party content."},
        "training_started": False}
    partition_path = output / "source-partition-r1.json"
    save(partition_path, partition)
    selection = {"kind": "fixed_xiangshan_essay_validation_selection_r1",
        "fixed_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_partition_sha256": checksum(partition_path),
        "documents": [{"repo": REPO, "commit": COMMIT, "path": FILE,
            "role": "validation_only", "source_group": REPO, "license": LICENSE}]}
    selection_path = output / "source-selection-r1.json"
    save(selection_path, selection)

    evidence_dir = output / "license-evidence"
    evidence_dir.mkdir(exist_ok=True)
    receipts = {}
    for name in ("LICENSE", "README.md"):
        data, receipt = fetch(f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/{name}")
        (evidence_dir / name).write_bytes(data)
        save(evidence_dir / f"{name}.receipt.json", receipt)
        receipts[name] = receipt
    license_text = (evidence_dir / "LICENSE").read_text(encoding="utf-8", errors="replace")
    readme = (evidence_dir / "README.md").read_text(encoding="utf-8", errors="replace")
    if "Attribution 4.0 International" not in license_text:
        raise RuntimeError("Pinned root LICENSE does not establish CC BY 4.0")
    if "XiangShan Documents are licensed under CC BY 4.0" not in readme:
        raise RuntimeError("Pinned README does not establish the document-text license scope")
    if "包云岗" not in readme or "XiangShan Document Site" not in readme:
        raise RuntimeError("Pinned README does not establish repository identity and author context")
    save(output / "license-evidence-manifest-r1.json", {
        "kind": "xiangshan_essay_cc_by_4_0_evidence_r1",
        "status": "pinned_document_license_and_project_identity_verified",
        "interpretation": "Pinned root LICENSE and README explicitly identify XiangShan Documents as CC BY 4.0. The selected article names Bao Yungang as author. Only original essay paragraphs are considered; quoted historical statements and external references are excluded.",
        "partition_sha256": checksum(partition_path), "selection_sha256": checksum(selection_path), "files": receipts})

    body, receipt = fetch(f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/{quote(FILE, safe='/')}")
    raw_dir = output / "raw"
    raw_dir.mkdir(exist_ok=True)
    raw_path = raw_dir / FILE
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    raw_path.write_bytes(body)
    save(raw_path.with_suffix(raw_path.suffix + ".receipt.json"), receipt)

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
        source = body.decode("utf-8-sig")
        for index, block in enumerate(article_blocks(source, rejected)):
            block = normalize(block)
            reason = quality_reason(block)
            if reason:
                rejected[reason] += 1
                continue
            full, prefix = canonical_hashes(block)
            if db.execute("SELECT 1 FROM hashes WHERE full=? OR prefix=? LIMIT 1", (full, prefix)).fetchone():
                rejected["parent_full_prefix"] += 1
                continue
            if fingerprints(block) & historical:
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
        current = fingerprints(row["text"])
        if current & seen:
            rejected["candidate_fingerprint_duplicate"] += 1
            continue
        seen.update(current)
        rows.append(row)
        if len(rows) >= MAX_ROWS:
            break
    for i, row in enumerate(rows, 1):
        row["inspection_label"] = f"XS-INNOV-R1-{i:03d}"

    status = "pending_human_review" if len(rows) >= 3 else "screened_out_insufficient_quality_volume"
    review = {"status": status, "scope": "Only displayed rows are reviewable; no unshown content is admitted.",
        "source_roles_fixed_before_body_fetch": True, "parent_full_prefix_check": "completed",
        "historical_fingerprint_check": "completed", "historical_review_files_checked": len(history_files),
        "historical_review_rows_checked": history_rows, "rows": rows}
    save(output / "review.json", review)
    lines = ["# 香山项目《我心中的创新》独立验证候选审核批次 r1", "",
        "用途仅限独立验证，不进入训练。来源是香山文档仓库固定提交中的署名中文文章；项目 README 明确文档采用 CC BY 4.0。文章观点和个人回忆应按作者观点理解，不作为无争议事实。已排除含直接引文、外部引用和链接的段落。",
        f"已筛查父模型索引及 {history_rows} 条有明确审核结论的历史审核文本；请逐条核对表达自然度、上下文、隐私及事实/观点边界。", ""]
    for row in rows:
        lines += [f"## {row['inspection_label']} · 独立验证", f"来源：{row['origin']}",
            f"版本历史：{row['history_url']}", f"署名：{ATTRIBUTION}",
            f"许可：{LICENSE} · {LICENSE_URL}", "", row["text"], "",
            "人工结论：待审核", "审核人：", "理由：", ""]
    (output / "review.md").write_text("\n".join(lines), encoding="utf-8")

    audit = {"status": "completed", "parent_full_prefix_overlap_rows": rejected["parent_full_prefix"],
        "historical_review_files_checked": len(history_files), "historical_review_rows_checked": history_rows,
        "historical_fingerprint_overlap_rows": rejected["historical_review_fingerprint"],
        "candidate_rows_before_cap": len(candidates), "selected_rows": len(rows),
        "selected_validation_tokens_with_eos": sum(row["tokens_with_eos"] for row in rows), "rejected": dict(rejected)}
    save(output / "history-dedup-audit.json", audit)
    manifest = {"kind": "xiangshan_innovation_independent_validation_pilot_r1", "status": status,
        "source": {"repo": REPO, "commit": COMMIT, "role": "validation_only", "license": LICENSE},
        "document": {"path": FILE, "origin": f"https://github.com/{REPO}/blob/{COMMIT}/{FILE}",
            "sha256": receipt["sha256"], "bytes": receipt["bytes"]},
        "source_partition_sha256": checksum(partition_path), "source_selection_sha256": checksum(selection_path),
        "license_evidence_sha256": checksum(output / "license-evidence-manifest-r1.json"),
        "parent_manifest_sha256": checksum(base / "manifest.json"), "tokenizer_sha256": tokenizer_meta["tokenizer_sha256"],
        "review_rows": len(rows), "candidate_validation_tokens_with_eos": audit["selected_validation_tokens_with_eos"],
        "history_dedup_audit": audit, "human_review_completed": False, "candidate_pool_admitted": False,
        "training_ready": False, "training_started": False, "sft_allowed": False,
        "limitations": ["Only three rows are available; this is a small, narrow source and topic sample.",
            "The essay mixes personal views and historical/scientific assertions; reviewer should not treat opinions as facts.",
            "Only individually approved displayed rows may be counted."]}
    save(output / "manifest.json", manifest)
    print(json.dumps({"status": status, "review_path": str(output / "review.md"), "rows": len(rows),
        "tokens": audit["selected_validation_tokens_with_eos"], "audit": audit, "training_started": False}, ensure_ascii=False))


if __name__ == "__main__":
    main()
