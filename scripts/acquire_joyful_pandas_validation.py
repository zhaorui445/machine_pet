"""Screen pinned Joyful-Pandas prose for validation-only use."""
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import sys
from urllib.request import Request, urlopen
import zipfile

import sentencepiece as spm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from petlm.foundation_diagnostics import compact
from petlm.pretrain_increment import CARD, CN_ID, EMAIL, PHONE, PRIVATE_DETAIL, canonical_hashes
from petlm.run import checksum
from petlm.wikimedia_prose import fingerprints, normalize


REPO = "datawhalechina/joyful-pandas"
COMMIT = "484d9eca039a1dca66ecbe80dbeafab28886caac"
BATCH = "joyful-pandas-validation-r1b"
LICENSE = "CC BY-NC-SA 4.0"
LICENSE_URL = "https://creativecommons.org/licenses/by-nc-sa/4.0/"
ATTRIBUTION = "耿远昊 (GYHHAHA) and Joyful-Pandas contributors"
FILES = [
    "source/Content/ch1.rst", "source/Content/ch2.rst", "source/Content/ch4.rst",
    "source/Content/ch5.rst", "source/Content/ch8.rst", "source/Content/ch10.rst",
]
MAX_ROWS = 20
ROOT_DIR = f"joyful-pandas-{COMMIT}"


def save(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fetch(url: str):
    request = Request(url, headers={"User-Agent": "PetLMResearch/1.0 (pinned educational prose screening)"})
    with urlopen(request, timeout=45) as response:
        data = response.read()
        receipt = {"url": url, "final_url": response.geturl(), "http_status": response.status,
            "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
            "bytes": len(data), "sha256": sha(data)}
    if receipt["http_status"] != 200:
        raise RuntimeError(f"unexpected HTTP status for {url}: {receipt['http_status']}")
    return data, receipt


def clean_blocks(rst: str):
    lines = rst.splitlines()
    heading_indexes = set()
    for i in range(1, len(lines)):
        if re.fullmatch(r"\s*[=\-~^`:#*+\"]{3,}\s*", lines[i]) and lines[i - 1].strip():
            heading_indexes.update((i - 1, i))
    blocks, current = [], []
    skip_indented = False

    def flush():
        nonlocal current
        block = " ".join(current).strip()
        current = []
        if not block:
            return
        block = re.sub(r"\.\.\s+\|[^|]+\|\s+replace::[^\n]*", " ", block)
        block = re.sub(r"\.\.\s+_[^:]+:\s*", " ", block)
        block = re.sub(r"`([^`]+?)\s*<https?://[^>]+>`_", r"\1", block)
        block = re.sub(r":(?:class|func|meth|attr|mod|ref|doc):`([^`]+)`", r"\1", block)
        block = re.sub(r"``([^`]+)``", r"\1", block)
        block = re.sub(r"`([^`]+)`_", r"\1", block)
        block = re.sub(r"\*\*([^*]+)\*\*|\*([^*]+)\*", r"\1\2", block)
        block = re.sub(r"\s+", " ", block).strip()
        if block:
            blocks.append(block)

    for i, line in enumerate(lines):
        if i in heading_indexes:
            flush()
            continue
        stripped = line.strip()
        if skip_indented:
            if not stripped or line[:1].isspace():
                continue
            skip_indented = False
        if not stripped:
            flush()
            continue
        if re.match(r"^\.\.\s+(?:ipython::|code-block::|sourcecode::|parsed-literal::|image::|figure::|toctree::|raw::|csv-table::|list-table::|include::|literalinclude::|math::|_\S+:)", stripped):
            flush()
            skip_indented = True
            continue
        if re.match(r"^(?:\.\.\s+(?:note|warning|admonition|tip|important|seealso)::|\.\.\s+\|)", stripped):
            flush()
            skip_indented = True
            continue
        if re.match(r"^(?:\*\s|[-+]\s|\d+[.)]\s|\|\s|[+|].*[+|]$)", stripped):
            flush()
            continue
        if stripped.startswith(".. "):
            flush()
            continue
        current.append(stripped)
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
    if len(re.findall(r"[\u3400-\u9fff]", text)) / max(1, len(text)) < .5:
        return "low_chinese_ratio"
    if len(re.findall(r"[。！？!?]", text)) < 2 or not re.search(r"[。！？!?][”’」』）)\"]*$", text):
        return "incomplete_sentence"
    if re.search(r"(?:的的|了了|。。|，，|,,|\.\.)", text):
        return "obvious_text_defect"
    if re.search(r"(?:上面的例子|上述例子|本例中|在本例中|这个例子|上一章|下一章|见图|如下所示)", text):
        return "context_dependent"
    return None


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: acquire_joyful_pandas_validation.py PROJECT_ROOT")
    project = Path(sys.argv[1]).resolve()
    cycle = project / "data/petlm/experiments/foundation-chinese-quality-cycle-r1"
    output = cycle / BATCH
    if output.exists():
        raise FileExistsError(output)
    archive = project / "data/petlm/raw/joyful-pandas-screening-r1/source.zip"
    if not archive.is_file():
        raise FileNotFoundError(archive)
    archive_hash = sha(archive.read_bytes())
    partition = {"kind": "joyful_pandas_validation_partition_r1",
        "status": "validation_role_and_exact_files_fixed_before_body_fetch",
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "training_sources": [], "validation_sources": [REPO], "test_sources": [],
        "source_group_rule": "The Joyful-Pandas source group is validation-only; no selected content may enter training.",
        "source": {"repo": REPO, "commit": COMMIT, "role": "validation_only",
            "license": LICENSE, "license_url": LICENSE_URL, "attribution": ATTRIBUTION,
            "files": FILES,
            "content_scope": "The pinned repository's online tutorial chapters only. Exclude printed-book assets, exercises, answer keys, author bio/contact data, code, tables and third-party material."},
        "training_started": False,
        "archive_note": "The pinned archive was downloaded earlier for source/license discovery; selected chapter bodies are fetched after fixing this partition."}
    output.mkdir(parents=True)
    partition_path = output / "source-partition-r1.json"
    save(partition_path, partition)
    selection = {"kind": "fixed_joyful_pandas_validation_selection_r1",
        "fixed_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_partition_sha256": checksum(partition_path), "archive_sha256": archive_hash,
        "documents": [{"repo": REPO, "commit": COMMIT, "path": path,
            "role": "validation_only", "source_group": REPO, "license": LICENSE} for path in FILES]}
    selection_path = output / "source-selection-r1.json"
    save(selection_path, selection)

    evidence_dir = output / "license-evidence"
    evidence_dir.mkdir(parents=True)
    with zipfile.ZipFile(archive) as zf:
        readme_data = zf.read(f"{ROOT_DIR}/README.md")
        license_data = zf.read(f"{ROOT_DIR}/LICENSE")
    readme = readme_data.decode("utf-8")
    license_text = license_data.decode("utf-8")
    if "本作品采用" not in readme or not re.search(
        r"https?://creativecommons\.org/licenses/by-nc-sa/4\.0/?", readme, re.I
    ):
        raise RuntimeError("README does not establish CC BY-NC-SA scope")
    if "Attribution-NonCommercial-ShareAlike 4.0 International" not in license_text:
        raise RuntimeError("LICENSE does not match CC BY-NC-SA 4.0")
    (evidence_dir / "README.md").write_bytes(readme_data)
    (evidence_dir / "LICENSE").write_bytes(license_data)
    evidence = {"kind": "joyful_pandas_license_evidence_r1",
        "status": "pinned_readme_and_exact_cc_by_nc_sa_license_verified",
        "interpretation": "The pinned README identifies Joyful-Pandas and explicitly licenses the work under CC BY-NC-SA 4.0. Use is noncommercial only, requires attribution, and adaptations must be shared under the same license. The batch is restricted to the repository's online tutorial chapters; do not infer rights to the separately described printed book or third-party materials.",
        "partition_sha256": checksum(partition_path), "selection_sha256": checksum(selection_path),
        "archive": {"path": str(archive), "sha256": archive_hash, "bytes": archive.stat().st_size},
        "readme_sha256": sha(readme_data), "license_sha256": sha(license_data)}
    save(output / "license-evidence-manifest-r1.json", evidence)

    raw_dir = output / "raw"
    downloaded = {}
    for rel in FILES:
        data, receipt = fetch(f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/{rel}")
        dest = raw_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        save(dest.with_suffix(dest.suffix + ".receipt.json"), receipt)
        downloaded[rel] = {"path": rel, "repo": REPO, "commit": COMMIT,
            "url": receipt["url"], "sha256": receipt["sha256"], "bytes": receipt["bytes"]}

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
    historical, history_rows = set(), 0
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
                history_rows += 1

    db = sqlite3.connect((base / "clean-index.sqlite").resolve().as_uri() + "?mode=ro", uri=True)
    candidates, rejected = [], Counter()
    try:
        for rel in FILES:
            content = (raw_dir / rel).read_text(encoding="utf-8-sig")
            for index, block in enumerate(clean_blocks(content)):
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
                    "commit": COMMIT, "raw_sha256": downloaded[rel]["sha256"],
                    "block_index": index, "tokens_with_eos": len(ids) + 1,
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
        row["inspection_label"] = f"JP-CN-R1-{i:03d}"

    status = "pending_human_review" if len(rows) >= 10 else "screening_failed_insufficient_quality_volume"
    review = {"status": status, "scope": "Only displayed rows are reviewable; no unshown candidate is admitted.",
        "source_roles_fixed_before_body_fetch": True,
        "parent_full_prefix_check": "completed", "historical_review_fingerprint_check": "completed",
        "historical_review_files_checked": len(history_files),
        "historical_review_rows_checked": history_rows, "rows": rows}
    save(output / "review.json", review)
    lines = ["# Joyful-Pandas 中文教程独立验证候选审核批次 r1", "",
        "用途仅限独立验证，不进入训练。固定提交和文件哈希。该仓库 README 明确将作品许可为 CC BY-NC-SA 4.0：仅限非商业使用，须署名，改编内容须相同方式共享。本批只取 source/Content 下的网页版教程章节，不取纸质书、习题答案、作者简介/联系信息、代码和第三方材料。", 
        f"已对父模型全文/前缀索引及 {history_rows} 条历史明确审核文本查重；以下段落仍需逐条检查上下文、自然度和是否残留代码说明。", ""]
    for row in rows:
        lines += [f"## {row['inspection_label']} · 独立验证", f"文件：{row['source_path']}",
            f"来源：https://github.com/{REPO}/blob/{COMMIT}/{row['source_path']}",
            f"提交历史：https://github.com/{REPO}/commits/{COMMIT}/{row['source_path']}",
            f"署名：{ATTRIBUTION}", f"许可：{LICENSE} · {LICENSE_URL}", "", row["text"], "",
            "人工结论：待审核", "审核人：", "理由：", ""]
    (output / "review.md").write_text("\n".join(lines), encoding="utf-8")
    audit = {"status": "completed", "historical_review_files_checked": len(history_files),
        "historical_review_rows_checked": history_rows, "candidate_rows_before_batch_cap": len(candidates),
        "selected_rows": len(rows), "selected_validation_tokens_with_eos": sum(x["tokens_with_eos"] for x in rows),
        "candidate_parent_overlap_rows_rejected": sum(v for k, v in rejected.items() if k.startswith("parent_full_prefix/")),
        "candidate_history_overlap_rows_rejected": sum(v for k, v in rejected.items() if k.startswith("historical_review_fingerprint/")),
        "rejected": dict(rejected)}
    save(output / "history-dedup-audit.json", audit)
    save(output / "manifest.json", {"kind": "joyful_pandas_validation_pilot_r1", "status": status,
        "source_partition_sha256": checksum(partition_path), "source_selection_sha256": checksum(selection_path),
        "license_evidence_sha256": checksum(output / "license-evidence-manifest-r1.json"),
        "archive_sha256": archive_hash, "parent_manifest_sha256": checksum(base / "manifest.json"),
        "tokenizer_sha256": token_meta["tokenizer_sha256"],
        "source": {"repo": REPO, "commit": COMMIT, "role": "validation_only", "license": LICENSE},
        "documents": list(downloaded.values()), "review_rows": len(rows),
        "candidate_validation_tokens_with_eos": sum(x["tokens_with_eos"] for x in rows),
        "history_dedup_audit": audit, "rejected": dict(rejected),
        "human_review_completed": False, "candidate_pool_admitted": False,
        "training_ready": False, "training_started": False, "sft_allowed": False,
        "commercial_use_allowed": False,
        "limitations": ["The CC BY-NC-SA license prohibits commercial use.",
            "Technical tutorial prose is not natural daily dialogue.",
            "Rows remain excluded until individually reviewed."]})
    print(json.dumps({"status": status, "review_path": str(output / "review.md"),
        "rows": len(rows), "tokens": sum(x["tokens_with_eos"] for x in rows),
        "audit": audit, "training_started": False}, ensure_ascii=False))


if __name__ == "__main__":
    main()
