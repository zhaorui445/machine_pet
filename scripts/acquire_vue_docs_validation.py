"""Acquire a small, pinned Vue Chinese documentation validation pilot."""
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


REPO = "vuejs-translations/docs-zh-cn"
COMMIT = "5c743ae8c4e87bba8170d92d42636c574288da27"
UPSTREAM = "vuejs/docs"
UPSTREAM_COMMIT = "f66b5825d64a722ea6abc6eaae9974aa09c0c109"
LICENSE = "CC-BY-NC-SA-4.0"
LICENSE_URL = "https://creativecommons.org/licenses/by-nc-sa/4.0/"
ATTRIBUTION = "Vue documentation contributors; translated by vuejs-translations/docs-zh-cn contributors"
FILES = [
    "src/guide/introduction.md",
    "src/guide/essentials/application.md",
    "src/guide/best-practices/security.md",
]
MAX_ROWS = 12
STRUCTURE = re.compile(r"^\s*(?:#{1,6}\s|[-*+]\s|\d+[.)]\s|>|\||```|~~~)|!\[|https?://|www\.|\[[^\]]+\]\(", re.M)
CONTENT = re.compile(r"自杀|自残|自伤|处方|服药|诊断|感染|癌症|赌博|博彩|枪支|弹药|爆炸物|色情")
END = re.compile(r"[。！？!?][”’」』）)\"]*$")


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
    req = Request(url, headers={"User-Agent": "PetLMResearch/1.0 (pinned Vue Chinese documentation screening)"})
    with urlopen(req, timeout=60) as response:
        data = response.read()
        receipt = {"url": url, "final_url": response.geturl(), "http_status": response.status,
                   "retrieved_at_utc": datetime.now(timezone.utc).isoformat(), "bytes": len(data), "sha256": sha(data)}
    if receipt["http_status"] != 200:
        raise ValueError(f"Unexpected HTTP status for {url}: {receipt['http_status']}")
    return data, receipt


def clean_blocks(markdown: str):
    markdown = re.sub(r"```.*?```|~~~.*?~~~", " ", markdown, flags=re.S)
    markdown = re.sub(r"<[^>]+>", " ", markdown)
    markdown = re.sub(r"`[^`]*`", " ", markdown)
    return re.split(r"\n\s*\n+", markdown)


def quality_reason(text: str):
    if not 90 <= len(text) <= 1400:
        return "length"
    if STRUCTURE.search(text) or "\ufffd" in text:
        return "markup_or_link"
    if re.search(r"\[[^\]]+\]", text) or re.search(r"<[^>]+>", text):
        return "markup_or_link"
    if CONTENT.search(text) or any(p.search(text) for p in (PHONE, EMAIL, CN_ID, CARD, PRIVATE_DETAIL)):
        return "privacy_or_out_of_scope"
    normalized = compact(text)
    if len(re.findall(r"[\u3400-\u9fff]", normalized)) / max(1, len(normalized)) < .55:
        return "low_chinese_ratio"
    if len(re.findall(r"[。！？!?]", text)) < 2 or not END.search(text):
        return "incomplete_sentences"
    if re.search(r"(?:的的|了了|。。|，，|,,|\.\.)", text):
        return "obvious_text_defect"
    if re.search(r"(?:中的|由于|假设)\s*[,，。)]|假设\s+已", text):
        return "removed_example_left_sentence_incomplete"
    if re.match(r"^(?:以上|上述|下图|上图|如图|本页|本章|下一页|接下来|因此|此外|但是)", text):
        return "context_dependent"
    return None


def main():
    project = Path(sys.argv[1]).resolve()
    output = project / "data/petlm/experiments/foundation-chinese-quality-cycle-r1/vue-docs-validation-r1d"
    if (output / "manifest.json").exists():
        raise FileExistsError(output)
    output.mkdir(parents=True, exist_ok=True)

    # Freeze source role and exact paths before downloading any document body.
    partition = {
        "kind": "vue_chinese_docs_validation_partition_r1",
        "status": "validation_role_fixed_before_text_download",
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "training_sources": [], "validation_sources": [REPO], "test_sources": [],
        "source_group_rule": "The Vue documentation source group is validation-only and cannot be used for training.",
        "source": {"repo": REPO, "commit": COMMIT, "upstream_repo": UPSTREAM,
                   "upstream_commit": UPSTREAM_COMMIT, "role": "validation_only",
                   "license": LICENSE, "license_url": LICENSE_URL,
                   "attribution": ATTRIBUTION, "files": FILES,
                   "content_scope": "Chinese guide prose only; code, examples, links, navigation, quotations, and embedded assets excluded."},
        "training_started": False,
    }
    partition_path = output / "source-partition-r1.json"
    save(partition_path, partition)
    selection = {"kind": "fixed_vue_validation_document_selection_r1",
                 "fixed_at_utc": datetime.now(timezone.utc).isoformat(),
                 "source_partition_sha256": digest(partition_path),
                 "documents": [{"repo": REPO, "commit": COMMIT, "path": path,
                                "role": "validation_only", "source_group": REPO,
                                "license": LICENSE} for path in FILES]}
    selection_path = output / "source-selection-r1.json"
    save(selection_path, selection)

    evidence_dir = output / "license-evidence"
    evidence = {}
    urls = {
        "translated-license": f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/LICENSE",
        "translation-readme": f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/README.md",
        "upstream-license": f"https://raw.githubusercontent.com/{UPSTREAM}/{UPSTREAM_COMMIT}/LICENSE",
        "upstream-readme": f"https://raw.githubusercontent.com/{UPSTREAM}/{UPSTREAM_COMMIT}/README.md",
    }
    for name, url in urls.items():
        data, receipt = fetch(url)
        (evidence_dir / f"{name}.txt").parent.mkdir(parents=True, exist_ok=True)
        (evidence_dir / f"{name}.txt").write_bytes(data)
        save(evidence_dir / f"{name}.receipt.json", receipt)
        evidence[name] = receipt
    zh_readme = (evidence_dir / "translation-readme.txt").read_text(encoding="utf-8")
    upstream_license = (evidence_dir / "upstream-license.txt").read_text(encoding="utf-8")
    if "CC BY-NC-SA 4.0" not in zh_readme or "except for all image files" not in upstream_license:
        raise ValueError("Expected documentation license statements were not found")
    save(output / "license-evidence-manifest-r1.json", {
        "kind": "vue_source_text_license_evidence_r1",
        "status": "validation_only_under_more_restrictive_cc_by_nc_sa_4_0",
        "interpretation": "Chinese translation README states CC BY-NC-SA 4.0; upstream repository LICENSE states non-image contents CC BY 4.0. Treat the Chinese text under the more restrictive NC-SA terms and exclude images/third-party material.",
        "partition_sha256": digest(partition_path), "selection_sha256": digest(selection_path),
        "files": evidence, "bodies_downloaded_before_partition": False,
    })

    downloaded = []
    raw_dir = output / "raw"
    base_url = f"https://raw.githubusercontent.com/{REPO}/{COMMIT}"
    for doc in selection["documents"]:
        data, receipt = fetch(f"{base_url}/{doc['path']}")
        path = raw_dir / doc["path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        save(path.with_suffix(path.suffix + ".receipt.json"), receipt)
        downloaded.append({**doc, "origin": f"https://github.com/{REPO}/blob/{COMMIT}/{doc['path']}",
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
    historical = set()
    history_files = [p for p in cycle.rglob("review.json") if p != output / "review.json"]
    history_rows = 0
    for path in history_files:
        try:
            old = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if "pending" in old.get("status", ""):
            continue
        for row in old.get("rows", []):
            text = row.get("text")
            if text and row.get("human_decision") in ("pass", "fail", "reject"):
                historical.update(fingerprints(text))
                history_rows += 1

    db = sqlite3.connect((base / "clean-index.sqlite").resolve().as_uri() + "?mode=ro", uri=True)
    candidates, rejected = [], Counter()
    try:
        for doc in downloaded:
            raw = (output / doc["raw_path"]).read_text(encoding="utf-8")
            for index, block in enumerate(clean_blocks(raw)):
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
                fp = fingerprints(text)
                if fp & historical:
                    rejected[f"historical_review_fingerprint/{doc['path']}"] += 1
                    continue
                encoded = tokenizer.encode(text)
                if tokenizer.unk_id() in encoded or compact(tokenizer.decode(encoded)) != compact(text):
                    rejected[f"tokenizer_roundtrip/{doc['path']}"] += 1
                    continue
                candidates.append({"id": full, "source": REPO, "source_group": REPO, "text": text,
                    "split": "validation", "split_group": REPO + ":" + doc["path"],
                    "source_path": doc["path"], "origin": doc["origin"], "history_url": doc["history_url"],
                    "attribution": ATTRIBUTION, "license": LICENSE, "license_url": LICENSE_URL,
                    "commit": COMMIT, "upstream_commit": UPSTREAM_COMMIT, "raw_sha256": doc["raw_sha256"],
                    "block_index": index, "tokens_with_eos": len(encoded) + 1,
                    "human_review_status": "pending", "human_decision": None,
                    "reviewer": None, "training_eligible": False})
    finally:
        db.close()

    unique, seen = [], set()
    for row in candidates:
        fp = fingerprints(row["text"])
        if fp & seen:
            rejected["candidate_fingerprint_duplicate"] += 1
            continue
        seen.update(fp)
        unique.append(row)
    rows = unique[:MAX_ROWS]
    review = {"status": "pending_human_review",
              "scope": "Only displayed sample rows are reviewable; unsampled candidates are not admitted.",
              "source_roles_fixed_before_sampling": True,
              "parent_full_prefix_check": "completed",
              "historical_review_fingerprint_check": "completed",
              "historical_review_files_checked": len(history_files),
              "historical_review_rows_checked": history_rows,
              "rows": rows}
    save(output / "review.json", review)
    lines = ["# Vue 中文文档独立验证候选审核批次 r1", "",
        "用途仅限独立验证，不进入训练。固定 Vue 官方中文翻译仓库及上游提交；按较严格的 CC BY-NC-SA 4.0 处理，并保留署名、非商业及相同方式共享条件。图片、代码、链接、导航、引用及第三方内容排除。",
        f"已对父模型全文/前缀索引和 {len(history_files)} 份历史审核记录（{history_rows} 条）进行排重；展示条目仍需逐条审核。", ""]
    for i, row in enumerate(rows, 1):
        lines.extend([f"## VUE-ZH-R1-{i:03d} · 独立验证", f"文件：{row['source_path']}",
            f"来源：{row['origin']}", f"作者历史：{row['history_url']}", f"署名：{ATTRIBUTION}",
            f"许可：{LICENSE} · {LICENSE_URL}", "", row["text"], "",
            "人工结论：待审核", "审核人：", "理由：", ""])
    (output / "review.md").write_text("\n".join(lines), encoding="utf-8")
    token_count = sum(row["tokens_with_eos"] for row in rows)
    audit = {"status": "complete_no_matches" if not any("parent_full_prefix" in k or "historical_review_fingerprint" in k for k in rejected) else "completed_with_rejections",
             "historical_review_files_checked": len(history_files),
             "historical_review_rows_checked": history_rows,
             "candidate_rows_after_parent_and_history_dedup": len(unique),
             "candidate_parent_overlap_rows_rejected": sum(v for k, v in rejected.items() if "parent_full_prefix" in k),
             "candidate_history_overlap_rows_rejected": sum(v for k, v in rejected.items() if "historical_review_fingerprint" in k)}
    save(output / "history-dedup-audit.json", audit)
    manifest = {"kind": "vue_chinese_docs_independent_validation_pilot_r1",
        "status": "pending_human_review", "source_partition_sha256": digest(partition_path),
        "source_selection_sha256": digest(selection_path),
        "license_evidence_sha256": checksum(output / "license-evidence-manifest-r1.json"),
        "parent_manifest_sha256": checksum(base / "manifest.json"),
        "tokenizer_sha256": tokenizer_meta["tokenizer_sha256"],
        "source": {"repo": REPO, "commit": COMMIT, "upstream_repo": UPSTREAM,
                   "upstream_commit": UPSTREAM_COMMIT, "role": "validation_only", "license": LICENSE},
        "documents": downloaded, "review_rows": len(rows),
        "candidate_validation_tokens_with_eos": token_count,
        "history_dedup_audit": audit, "rejected": dict(rejected),
        "human_review_completed": False, "candidate_pool_admitted": False,
        "training_ready": False, "training_started": False, "sft_allowed": False,
        "limitations": ["Technical documentation is not natural daily dialogue.",
            "Candidate rows are not approved until individually reviewed.",
            "The Chinese README states CC BY-NC-SA 4.0; preserve the more restrictive terms and attribution."]}
    save(output / "manifest.json", manifest)
    print(json.dumps({"status": manifest["status"], "review_rows": len(rows),
        "candidate_validation_tokens_with_eos": token_count, "history_dedup_audit": audit,
        "rejected": dict(rejected), "training_started": False}, ensure_ascii=False))


if __name__ == "__main__":
    main()
