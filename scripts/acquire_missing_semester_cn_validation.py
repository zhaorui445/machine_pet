"""Screen pinned Missing Semester Chinese lecture prose for validation-only use."""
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


REPO = "missing-semester-cn/missing-semester-cn.github.io"
COMMIT = "fa994facd3556a6f1b71a0e844e8a46d75cab7ff"
BATCH = "missing-semester-cn-validation-r1d"
LICENSE = "CC BY-NC-SA 4.0"
LICENSE_URL = "https://creativecommons.org/licenses/by-nc-sa/4.0/"
ATTRIBUTION = "The Missing Semester 中文翻译项目及各讲义贡献者"
FILES = [
    "_2020/course-shell.md",
    "_2020/shell-tools.md",
    "_2020/data-wrangling.md",
    "_2020/command-line.md",
]
MAX_ROWS = 20


def save(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fetch(url: str):
    request = Request(url, headers={"User-Agent": "PetLMResearch/1.0 (pinned Missing Semester Chinese validation screening)"})
    with urlopen(request, timeout=45) as response:
        data = response.read()
        receipt = {"url": url, "final_url": response.geturl(), "http_status": response.status,
            "retrieved_at_utc": datetime.now(timezone.utc).isoformat(), "bytes": len(data), "sha256": sha(data)}
    if receipt["http_status"] != 200:
        raise RuntimeError(f"unexpected HTTP status for {url}: {receipt['http_status']}")
    return data, receipt


def clean_blocks(markdown: str):
    blocks, current, fence = [], [], None

    def flush():
        nonlocal current
        block = " ".join(current).strip()
        current = []
        block = re.sub(r"<!--.*?-->", " ", block)
        block = re.sub(r"<[^>]+>", " ", block)
        block = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", block)
        block = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", block)
        block = re.sub(r"`([^`]*)`", r"\1", block)
        block = re.sub(r"\*\*([^*]+)\*\*|__([^_]+)__", r"\1\2", block)
        block = re.sub(r"\*([^*]+)\*|_([^_]+)_", r"\1\2", block)
        block = re.sub(r"\\\((.*?)\\\)|\\\[(.*?)\\\]", r"\1\2", block)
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
        if re.match(r"^\s*(?:#{1,6}\s|[-*+]\s|\d+[.)]\s|\||>|<script|<style)", line):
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
    if re.search(r"(?:TODO|FIXME|https?://|www\.|\{\{|\}\})", text, re.I):
        return "markup_or_external_link"
    if re.search(r"[。！？][。！？]|\s{2,}|\b(?:undefined|null)\b", text):
        return "formatting_artifact"
    if len(re.findall(r"[\u3400-\u9fff]", text)) / max(1, len(text)) < .5:
        return "low_chinese_ratio"
    if len(re.findall(r"[。！？!?；;]", text)) < 2 or not re.search(r"[。！？!?][”’」』）)\"]*$", text):
        return "incomplete_sentence"
    if re.search(r"(?:的的|了了|。。|，，|,,|\.\.)", text):
        return "obvious_text_defect"
    if re.search(r"(?:如上图|如下图|见上文|如前所述|回到上面|本节|本章|上一节|下一节|请看下图|上面这段|上例|上面的|从上面的信息|这个参数|下面这个函数|这段表达式|(?:参见|请参阅)\s*(?:这里|此处))", text):
        return "context_dependent"
    if re.search(r"\bkill\s+-TERM\s*[。.!?]", text):
        return "incomplete_command_example"
    return None


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: acquire_missing_semester_cn_validation.py PROJECT_ROOT")
    project = Path(sys.argv[1]).resolve()
    cycle = project / "data/petlm/experiments/foundation-chinese-quality-cycle-r1"
    output = cycle / BATCH
    if output.exists():
        raise FileExistsError(output)
    for prior_name in ("missing-semester-cn-validation-r1", "missing-semester-cn-validation-r1b", "missing-semester-cn-validation-r1c"):
        prior = cycle / prior_name
        prior_manifest_path = prior / "manifest.json"
        if not prior_manifest_path.exists():
            continue
        prior_manifest = json.loads(prior_manifest_path.read_text(encoding="utf-8"))
        if prior_manifest.get("status") != "pending_human_review":
            continue
        prior_manifest.update(status="superseded_quality_screen", candidate_pool_admitted=False,
            human_review_completed=False, training_ready=False, training_started=False,
            exclusion_note="Withdrawn before human review after screening found context-dependent excerpts and incomplete example text. Do not review or admit this attempt.")
        save(prior_manifest_path, prior_manifest)
        prior_review_path = prior / "review.json"
        prior_review = json.loads(prior_review_path.read_text(encoding="utf-8"))
        prior_review.update(status="superseded_quality_screen",
            scope="Withdrawn before human review. Do not review or admit these rows.")
        save(prior_review_path, prior_review)
        prior_md_path = prior / "review.md"
        prior_content = prior_md_path.read_text(encoding="utf-8")
        if not prior_content.startswith("【已撤回：不要审核或纳入】"):
            prior_md_path.write_text("【已撤回：不要审核或纳入】\n\n" + prior_content, encoding="utf-8")

    partition = {"kind": "missing_semester_cn_validation_partition_r1",
        "status": "validation_role_and_exact_files_fixed_before_body_fetch",
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "training_sources": [], "validation_sources": [REPO], "test_sources": [],
        "source_group_rule": "The pinned Chinese Missing Semester source group is validation-only; selected content cannot enter training.",
        "source": {"repo": REPO, "commit": COMMIT, "role": "validation_only",
            "license": LICENSE, "license_url": LICENSE_URL, "attribution": ATTRIBUTION,
            "files": FILES,
            "content_scope": "Four README-listed 2020 Chinese lecture Markdown files only; exclude code, lists, exercises, assets, external quotations and third-party material."},
        "training_started": False}
    output.mkdir(parents=True)
    partition_path = output / "source-partition-r1.json"
    save(partition_path, partition)
    selection = {"kind": "fixed_missing_semester_cn_validation_selection_r1",
        "fixed_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_partition_sha256": checksum(partition_path),
        "documents": [{"repo": REPO, "commit": COMMIT, "path": path,
            "role": "validation_only", "source_group": REPO, "license": LICENSE} for path in FILES]}
    selection_path = output / "source-selection-r1.json"
    save(selection_path, selection)

    evidence_dir = output / "license-evidence"
    evidence_dir.mkdir()
    readme_data, readme_receipt = fetch(f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/README.md")
    readme_text = readme_data.decode("utf-8-sig")
    license_url_pattern = r"https?://creativecommons\.org/licenses/by-nc-sa/4\.0/?"
    if "Missing Semester" not in readme_text or "本课程的所有内容" not in readme_text or not re.search(license_url_pattern, readme_text):
        raise RuntimeError("Pinned README does not establish course identity, content scope, and CC BY-NC-SA 4.0")
    (evidence_dir / "README.md").write_bytes(readme_data)
    save(evidence_dir / "README.md.receipt.json", readme_receipt)
    save(output / "license-evidence-manifest-r1.json", {
        "kind": "missing_semester_cn_license_evidence_r1",
        "status": "pinned_readme_explicitly_scopes_cc_by_nc_sa_to_course_content",
        "interpretation": "The pinned README says all course content, including lectures, exercises, and videos, is CC BY-NC-SA 4.0. This sample is noncommercial validation-only; attribute the translation project and preserve ShareAlike for adaptations. Exercise prompts and third-party quoted material are excluded.",
        "partition_sha256": checksum(partition_path), "selection_sha256": checksum(selection_path),
        "readme": readme_receipt})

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
            source_text = (raw_dir / rel).read_text(encoding="utf-8-sig")
            for index, block in enumerate(clean_blocks(source_text)):
                block = normalize(block)
                block = re.sub(r"(?<=[，。；：！？])\s+", "", block)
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
        row["inspection_label"] = f"MS-CN-R1-{i:03d}"

    status = "pending_human_review" if len(rows) >= 8 else "screening_failed_insufficient_quality_volume"
    review = {"status": status, "scope": "Only displayed rows are reviewable; no unshown candidate is admitted.",
        "source_roles_fixed_before_body_fetch": True, "parent_full_prefix_check": "completed",
        "historical_review_fingerprint_check": "completed", "historical_review_files_checked": len(history_files),
        "historical_review_rows_checked": history_rows, "rows": rows}
    save(output / "review.json", review)
    lines = ["# The Missing Semester 中文讲义独立验证候选审核批次 r1", "",
        "用途仅限独立验证，不进入训练。固定中文站提交和逐文件哈希。README 明确规定课程全部内容采用 CC BY-NC-SA 4.0：仅限非商业使用，须署名，改编作品须相同方式共享。本批只取 README 列出的 2020 课程讲义，排除代码、列表、练习题、资源、外部引文和第三方材料。",
        f"已对父模型全文/前缀索引及 {history_rows} 条历史明确审核文本查重；请逐条检查正文自然度、完整性和上下文独立性。", ""]
    for row in rows:
        lines += [f"## {row['inspection_label']} · 独立验证", f"文件：{row['source_path']}",
            f"来源：{row['origin']}", f"提交历史：{row['history_url']}", f"署名：{ATTRIBUTION}",
            f"许可：{LICENSE} · {LICENSE_URL}", "", row["text"], "", "人工结论：待审核", "审核人：", "理由：", ""]
    (output / "review.md").write_text("\n".join(lines), encoding="utf-8")

    audit = {"status": "completed", "historical_review_files_checked": len(history_files),
        "historical_review_rows_checked": history_rows, "candidate_rows_before_batch_cap": len(candidates),
        "selected_rows": len(rows), "selected_validation_tokens_with_eos": sum(x["tokens_with_eos"] for x in rows),
        "candidate_parent_overlap_rows_rejected": sum(v for k, v in rejected.items() if k.startswith("parent_full_prefix/")),
        "candidate_history_overlap_rows_rejected": sum(v for k, v in rejected.items() if k.startswith("historical_review_fingerprint/")),
        "rejected": dict(rejected)}
    save(output / "history-dedup-audit.json", audit)
    save(output / "manifest.json", {"kind": "missing_semester_cn_validation_pilot_r1", "status": status,
        "source_partition_sha256": checksum(partition_path), "source_selection_sha256": checksum(selection_path),
        "license_evidence_sha256": checksum(output / "license-evidence-manifest-r1.json"),
        "parent_manifest_sha256": checksum(base / "manifest.json"), "tokenizer_sha256": token_meta["tokenizer_sha256"],
        "source": {"repo": REPO, "commit": COMMIT, "role": "validation_only", "license": LICENSE},
        "documents": list(downloaded.values()), "review_rows": len(rows),
        "candidate_validation_tokens_with_eos": sum(x["tokens_with_eos"] for x in rows),
        "history_dedup_audit": audit, "rejected": dict(rejected), "human_review_completed": False,
        "candidate_pool_admitted": False, "training_ready": False, "training_started": False,
        "sft_allowed": False, "commercial_use_allowed": False,
        "limitations": ["Technical coursework is not natural daily conversation.",
            "CC BY-NC-SA 4.0 restricts this material to noncommercial use and requires ShareAlike.",
            "Only individually approved displayed rows may be included in validation totals."]})
    print(json.dumps({"status": status, "review_path": str(output / "review.md"), "rows": len(rows),
        "tokens": sum(x["tokens_with_eos"] for x in rows), "audit": audit, "training_started": False}, ensure_ascii=False))


if __name__ == "__main__":
    main()
