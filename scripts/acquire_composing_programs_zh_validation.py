"""Acquire a pinned Composing Programs Chinese validation pilot."""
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
from petlm.pretrain_increment import canonical_hashes
from petlm.run import checksum
from petlm.wikimedia_prose import fingerprints, normalize

REPO = "csfive/composing-programs-zh"
COMMIT = "8943e57c5e890da12f373d109d40fd9beea14271"
BATCH = "composing-programs-zh-validation-r1"
LICENSE = "CC-BY-SA-4.0"
LICENSE_URL = "https://creativecommons.org/licenses/by-sa/4.0/"
ATTRIBUTION = "CS Five 中文翻译贡献者；原书 John DeNero，基于 SICP 作者 Harold Abelson 与 Gerald Jay Sussman"
FILES = [
    "sicp/1/1.md", "sicp/1/2.md", "sicp/1/3.md", "sicp/1/5.md",
    "sicp/2/1.md", "sicp/2/3.md", "sicp/2/5.md", "sicp/2/7.md",
    "sicp/3/1.md", "sicp/3/2.md", "sicp/4/2.md", "sicp/4/6.md",
]
MAX_ROWS = 12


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
    request = Request(url, headers={"User-Agent": "PetLMResearch/1.0 (pinned Chinese textbook screening)"})
    with urlopen(request, timeout=60) as response:
        data = response.read()
        receipt = {"url": url, "final_url": response.geturl(), "http_status": response.status,
                   "retrieved_at_utc": datetime.now(timezone.utc).isoformat(), "bytes": len(data),
                   "sha256": sha(data)}
    if receipt["http_status"] != 200:
        raise ValueError(f"Unexpected HTTP status for {url}: {receipt['http_status']}")
    return data, receipt


def clean_blocks(markdown: str):
    markdown = re.sub(r"^---\s*$.*?^---\s*$", " ", markdown, flags=re.S | re.M)
    markdown = re.sub(r"```.*?```|~~~.*?~~~", " ", markdown, flags=re.S)
    markdown = re.sub(r"<[^>]+>", " ", markdown)
    return re.split(r"\n\s*\n+", markdown)


def quality_reason(text: str):
    if not 120 <= len(text) <= 1400:
        return "length"
    if re.search(r"^\s*(?:#{1,6}\s|[-*+]\s|\d+[.)]\s|>|\|)", text, flags=re.M):
        return "heading_or_list"
    if re.search(r"https?://|www\.|\[[^\]]+\]\([^)]*\)|`|\{[^}]*\}|\b(?:lambda|def|return|if|else|class|import)\b", text):
        return "link_or_code"
    if "\ufffd" in text or re.search(r"(?:TODO|FIXME|译者注：待)", text, flags=re.I):
        return "placeholder"
    normalized = compact(text)
    if len(re.findall(r"[\u3400-\u9fff]", normalized)) / max(1, len(normalized)) < .62:
        return "low_chinese_ratio"
    if len(re.findall(r"[。！？!?]", text)) < 2 or not re.search(r"[。！？!?][”’」』）)\"]*$", text):
        return "incomplete_sentences"
    if re.search(r"(?:的的|了了|。。|，，|,,|\.{2,})", text):
        return "obvious_text_defect"
    if re.match(r"^(?:上述|如下|如图|本节|本章|这一节|这一章|接下来|因此|此外|但是)", text):
        return "context_dependent"
    return None


def main():
    project = Path(sys.argv[1]).resolve()
    ledger = Path(sys.argv[2]).resolve()
    cycle = ledger / "data/petlm/experiments/foundation-chinese-quality-cycle-r1"
    output = cycle / BATCH
    if (output / "manifest.json").exists():
        raise FileExistsError(output)
    output.mkdir(parents=True, exist_ok=True)

    partition = {
        "kind": "composing_programs_chinese_validation_partition_r1",
        "status": "validation_role_fixed_before_text_download",
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "training_sources": [], "validation_sources": [REPO], "test_sources": [],
        "source_group_rule": "This pinned Chinese translation repository is validation-only and cannot be used for training.",
        "source": {"repo": REPO, "commit": COMMIT, "role": "validation_only", "license": LICENSE,
                   "license_url": LICENSE_URL, "attribution": ATTRIBUTION, "files": FILES,
                   "content_scope": "Chinese explanatory textbook prose only; code, links, navigation, and assets excluded."},
        "training_started": False,
    }
    partition_path = output / "source-partition-r1.json"
    save(partition_path, partition)
    selection_path = output / "source-selection-r1.json"
    save(selection_path, {"kind": "fixed_composing_programs_zh_validation_selection_r1",
                          "fixed_at_utc": datetime.now(timezone.utc).isoformat(),
                          "source_partition_sha256": digest(partition_path),
                          "documents": [{"repo": REPO, "commit": COMMIT, "path": p,
                                         "role": "validation_only", "source_group": REPO,
                                         "license": LICENSE} for p in FILES]})

    base_url = f"https://raw.githubusercontent.com/{REPO}/{COMMIT}"
    evidence_dir = output / "license-evidence"
    evidence_dir.mkdir(exist_ok=True)
    evidence = {}
    for name, path in (("repository-license.txt", "LICENSE"), ("repository-readme.md", "README.md"),
                       ("translation-about.md", "sicp/about.md")):
        data, receipt = fetch(f"{base_url}/{path}")
        destination = evidence_dir / name
        destination.write_bytes(data)
        save(destination.with_suffix(destination.suffix + ".receipt.json"), receipt)
        evidence[name] = receipt
    license_text = (evidence_dir / "repository-license.txt").read_text(encoding="utf-8-sig")
    readme = (evidence_dir / "repository-readme.md").read_text(encoding="utf-8-sig")
    about = (evidence_dir / "translation-about.md").read_text(encoding="utf-8-sig")
    if "MIT License" not in license_text or "正文同样以相同许可发布" not in about or "中文翻译" not in readme:
        raise ValueError("Repository license or translated-prose scope could not be verified")
    save(output / "license-evidence-manifest-r1.json", {
        "kind": "composing_programs_zh_license_evidence_r1",
        "status": "repository_code_mit_and_translated_prose_cc_by_sa_verified",
        "interpretation": "The repository LICENSE covers site code. README/about explicitly state that the Chinese translation text is a derivative work released under the source book's CC BY-SA license; code blocks and site assets remain excluded.",
        "partition_sha256": digest(partition_path), "selection_sha256": digest(selection_path),
        "files": evidence, "bodies_downloaded_before_partition": False,
    })

    base = project / "data/petlm/prepared-chinese-v26r1-strict"
    token_dir = project / "data/petlm/tokens-chinese-v26r1-strict-24k"
    parent_meta = json.loads((base / "clean-index.meta.json").read_text(encoding="utf-8"))
    token_meta = json.loads((token_dir / "manifest.json").read_text(encoding="utf-8"))
    if checksum(base / "manifest.json") != parent_meta["snapshot_manifest_sha256"] or checksum(base / "clean-index.sqlite") != parent_meta["index_sha256"]:
        raise ValueError("Parent corpus or index integrity check failed")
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

    documents, receipts = [], {}
    raw_dir = output / "raw"
    for path in FILES:
        data, receipt = fetch(f"{base_url}/{path}")
        raw_path = raw_dir / path
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        raw_path.write_bytes(data)
        save(raw_path.with_suffix(raw_path.suffix + ".receipt.json"), receipt)
        receipts[path] = receipt
        documents.append({"repo": REPO, "commit": COMMIT, "path": path, "role": "validation_only",
                          "source_group": REPO, "license": LICENSE, "title": Path(path).stem,
                          "origin": f"https://github.com/{REPO}/blob/{COMMIT}/{path}",
                          "history_url": f"https://github.com/{REPO}/commits/{COMMIT}/{path}",
                          "attribution": ATTRIBUTION, "raw_path": str(raw_path.relative_to(output)),
                          "raw_sha256": receipt["sha256"], "bytes": len(data)})

    database = sqlite3.connect((base / "clean-index.sqlite").resolve().as_uri() + "?mode=ro", uri=True)
    candidates, rejected = [], Counter()
    try:
        for document in documents:
            markdown = (output / document["raw_path"]).read_text(encoding="utf-8-sig")
            for block_index, block in enumerate(clean_blocks(markdown)):
                text = normalize(re.sub(r"\s+", " ", block.strip()))
                text = re.sub(r"(?<=[\u3400-\u9fff])\s+(?=[\u3400-\u9fff])", "", text)
                reason = quality_reason(text)
                if reason:
                    rejected[f"{reason}/{document['path']}"] += 1
                    continue
                full_hash, prefix_hash = canonical_hashes(text)
                if database.execute("SELECT 1 FROM hashes WHERE full=? OR prefix=? LIMIT 1", (full_hash, prefix_hash)).fetchone():
                    rejected["parent_full_prefix"] += 1
                    continue
                if fingerprints(text) & historical:
                    rejected["historical_review_fingerprint"] += 1
                    continue
                encoded = tokenizer.encode(text)
                if tokenizer.unk_id() in encoded or compact(tokenizer.decode(encoded)) != compact(text):
                    rejected["tokenizer_roundtrip"] += 1
                    continue
                candidates.append({"id": full_hash, "source": REPO, "source_group": REPO,
                                   "text": text, "split": "validation", "split_group": f"{REPO}:{document['path']}",
                                   "source_path": document["path"], "title": document["title"],
                                   "origin": document["origin"], "history_url": document["history_url"],
                                   "attribution": ATTRIBUTION, "license": LICENSE, "license_url": LICENSE_URL,
                                   "commit": COMMIT, "raw_sha256": document["raw_sha256"], "block_index": block_index,
                                   "tokens_with_eos": len(encoded) + 1, "human_review_status": "pending",
                                   "human_decision": None, "reviewer": None, "training_eligible": False})
    finally:
        database.close()

    selected, seen = [], set()
    for row in candidates:
        current = fingerprints(row["text"])
        if current & seen:
            rejected["candidate_fingerprint_duplicate"] += 1
            continue
        seen.update(current)
        selected.append(row)
        if len(selected) >= MAX_ROWS:
            break

    review = {"status": "pending_human_review", "scope": "Only displayed sample rows are reviewable; unsampled candidates are not admitted.",
              "source_roles_fixed_before_sampling": True, "parent_full_prefix_check": "completed",
              "historical_review_fingerprint_check": "completed", "historical_review_files_checked": len(history_files),
              "historical_review_rows_checked": historical_rows, "rows": selected}
    save(output / "review.json", review)
    lines = ["# Composing Programs 中文译本独立验证候选审核批次 r1", "",
             "用途仅限独立验证，不进入训练。固定 csfive/composing-programs-zh 提交；README/about 明确中文译文正文以原书 CC BY-SA 许可发布，仓库 MIT 仅覆盖站点代码。只保留可独立理解的中文教材说明，排除代码、链接、标题、导航和资产。",
             f"已对父模型全文/前缀索引和 {historical_rows} 条已有明确审核结论的历史样本进行排重；展示候选仍须逐条审核。", ""]
    for index, row in enumerate(selected, 1):
        lines += [f"## COMPOSING-ZH-R1-{index:03d} · 独立验证", f"文件：{row['source_path']}",
                  f"标题：{row['title']}", f"来源：{row['origin']}", f"作者历史：{row['history_url']}",
                  f"署名：{ATTRIBUTION}", f"许可：{LICENSE} · {LICENSE_URL}", "", row["text"], "",
                  "人工结论：待审核", "审核人：", "理由：", ""]
    (output / "review.md").write_text("\n".join(lines), encoding="utf-8")

    token_count = sum(row["tokens_with_eos"] for row in selected)
    audit = {"status": "completed", "historical_review_files_checked": len(history_files),
             "historical_review_rows_checked": historical_rows, "candidate_rows_after_parent_and_history_dedup": len(candidates),
             "candidate_parent_overlap_rows_rejected": rejected.get("parent_full_prefix", 0),
             "candidate_history_overlap_rows_rejected": rejected.get("historical_review_fingerprint", 0),
             "candidate_batch_duplicate_rows_rejected": rejected.get("candidate_fingerprint_duplicate", 0)}
    save(output / "history-dedup-audit.json", audit)
    manifest = {"kind": "composing_programs_zh_independent_validation_pilot_r1", "status": "pending_human_review",
                "source_partition_sha256": digest(partition_path), "source_selection_sha256": digest(selection_path),
                "license_evidence_sha256": checksum(output / "license-evidence-manifest-r1.json"),
                "parent_manifest_sha256": checksum(base / "manifest.json"), "tokenizer_sha256": token_meta["tokenizer_sha256"],
                "source": {"repo": REPO, "commit": COMMIT, "role": "validation_only", "license": LICENSE},
                "documents": documents, "review_rows": len(selected), "candidate_validation_tokens_with_eos": token_count,
                "history_dedup_audit": audit, "rejected": dict(rejected), "human_review_completed": False,
                "candidate_pool_admitted": False, "training_ready": False, "training_started": False, "sft_allowed": False,
                "limitations": ["Technical textbook prose is not daily dialogue.", "Rows are not approved until individually reviewed.", "This is not a frozen blind benchmark."]}
    save(output / "manifest.json", manifest)

    relative = f"data/petlm/experiments/foundation-chinese-quality-cycle-r1/{BATCH}"
    readiness_path = cycle / "corpus-readiness-r1.json"
    readiness = json.loads(readiness_path.read_text(encoding="utf-8"))
    readiness.setdefault("pending_candidate_pilots", {})[BATCH] = {"path": f"{relative}/manifest.json", "review_path": f"{relative}/review.md",
        "source": REPO, "role": "validation_only", "rows": len(selected), "candidate_validation_tokens": token_count,
        "license": LICENSE, "status": "pending_human_review", "approved_tokens": 0, "training_started": False}
    readiness["updated_date"] = datetime.now(timezone.utc).date().isoformat()
    readiness["training_ready"] = False
    save(readiness_path, readiness)
    status_path = cycle / "cycle-status-r1.json"
    status = json.loads(status_path.read_text(encoding="utf-8"))
    status.update(status="validation_candidate_pending_review_corpus_not_ready", foundation_training_allowed=False, sft_allowed=False)
    status.setdefault("candidate_pilots", {})[BATCH] = {"path": f"{relative}/manifest.json", "review_path": f"{relative}/review.md",
        "status": "pending_human_review", "training_source_groups": [], "independent_validation_source_groups": [REPO],
        "reviewed_rows": 0, "candidate_validation_rows": len(selected), "candidate_validation_tokens": token_count,
        "approved_train_rows": 0, "approved_train_tokens": 0, "approved_validation_rows": 0, "approved_validation_tokens": 0,
        "candidate_pool_admitted": False, "training_ready": False, "training_started": False}
    status.setdefault("artifacts", {})[BATCH] = {"path": f"{relative}/manifest.json", "sha256": checksum(output / "manifest.json")}
    status["artifacts"]["corpus_readiness_audit"]["sha256"] = checksum(readiness_path)
    status["next_action"] = f"Review the {len(selected)} displayed Composing Programs Chinese validation candidates in {relative}/review.md; candidates remain excluded from approved totals until individually accepted. Foundation training and SFT remain disabled."
    save(status_path, status)
    print(json.dumps({"status": "pending_human_review", "review_path": str(output / "review.md"), "review_rows": len(selected),
                      "candidate_validation_tokens_with_eos": token_count, "history_dedup_audit": audit,
                      "rejected": dict(rejected), "approved_tokens_added": 0, "training_started": False}, ensure_ascii=False))


if __name__ == "__main__":
    main()
