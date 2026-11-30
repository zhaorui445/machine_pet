"""Acquire a pinned Pro Git Chinese validation-only screening batch."""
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
from acquire_dubbo_docs_validation import digest, save


REPO = "progit/progit2-zh"
COMMIT = "015bb99547d417bf9b060ff0267c76daba8a3167"
LICENSE = "CC BY-NC-SA 3.0 Unported"
LICENSE_URL = "https://creativecommons.org/licenses/by-nc-sa/3.0/"
ATTRIBUTION = "Pro Git, Second Edition Chinese translation contributors; upstream authors Scott Chacon and Ben Straub"
BATCH = "progit-zh-validation-r1c"
MAX_ROWS = 40
MAX_ROW_TOKENS = 900
MIN_ROWS_FOR_SUBMISSION = 10
MIN_TOKENS_FOR_SUBMISSION = 3000
STRUCTURE = re.compile(r"^\s*(?:={2,}\s|[-*+.]\s|\d+[.)]\s|>|\||\[source|image::|include::|----|====)|https?://|link:[^[]+\[", re.M)
CONTEXT = re.compile(r"(?:本章|本节|本书|上一节|下一节|上文|下文|如图|如表|见第|参见|请参阅|正如前面|如下所示|继续阅读)")
SENTENCE_END = re.compile(r"[。！？!?][”’」』）)\"]*$")


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fetch(url: str):
    request = Request(url, headers={"User-Agent": "PetLMResearch/1.0 (pinned Pro Git Chinese source screening)"})
    with urlopen(request, timeout=60) as response:
        data = response.read()
        receipt = {"url": url, "final_url": response.geturl(), "http_status": response.status,
                   "retrieved_at_utc": datetime.now(timezone.utc).isoformat(), "bytes": len(data),
                   "sha256": sha(data)}
    if receipt["http_status"] != 200:
        raise ValueError(f"Unexpected HTTP status for {url}: {receipt['http_status']}")
    return data, receipt


def clean_blocks(asciidoc: str):
    text = re.sub(r"(?s)////.*?////|----.*?----|image::[^\n]*|include::[^\n]*", " ", asciidoc)
    text = re.sub(r"(?m)^\[.*?\]\s*$|^\.[^\n]*$|^\[\[[^\n]*$|^\({3}.*?\){3}$", " ", text)
    blocks = []
    for raw in re.split(r"\n\s*\n", text):
        lines = []
        for line in raw.splitlines():
            if not line.strip() or re.match(r"^\s*(?:={2,}|[-*+.]\s|\d+[.)]\s|>|\||\[source|----|image::|include::)", line):
                continue
            line = re.sub(r"https?://\S+", " ", line)
            line = re.sub(r"link:[^\[]+\[([^\]]*)\]", r"\1", line)
            line = re.sub(r"(?:\*{1,2}|_{1,2})(.*?)\1", r"\1", line)
            line = re.sub(r"\+{3,}|\{[^}]+\}|\[\[[^]]+\]\]", " ", line)
            lines.append(line.strip())
        block = normalize(re.sub(r"\s+", " ", " ".join(lines)).strip())
        block = re.sub(r"(?<=[，。！？；：])\s+", "", block)
        block = re.sub(r"(?<=[\u3400-\u9fff])\s+(?=[\u3400-\u9fff])", "", block)
        if block:
            blocks.append(block)
    return blocks


def quality_reason(text: str):
    if not 90 <= len(text) <= 1800:
        return "length"
    if STRUCTURE.search(text) or re.search(r"\[.*?\]|\{[^}]*\}|<[^>]*>|`|\\[a-zA-Z]+", text):
        return "markup_or_code"
    if CONTEXT.search(text):
        return "context_dependent"
    if any(pattern.search(text) for pattern in (PHONE, EMAIL, CN_ID, CARD, PRIVATE_DETAIL)):
        return "privacy"
    normalized = compact(text)
    if len(re.findall(r"[\u3400-\u9fff]", normalized)) / max(1, len(normalized)) < .62:
        return "low_chinese_ratio"
    if not SENTENCE_END.search(text) or len(re.findall(r"[。！？!?；;]", text)) < 1:
        return "incomplete_sentence"
    if re.search(r"(?:的的|了了|。。|，，|,,|\?\?|TODO|FIXME)", text):
        return "text_defect"
    return None


def main():
    project = Path(sys.argv[1]).resolve()
    ledger = Path(sys.argv[2]).resolve()
    cycle = ledger / "data/petlm/experiments/foundation-chinese-quality-cycle-r1"
    output = cycle / BATCH
    if (output / "manifest.json").exists():
        raise FileExistsError(output)
    output.mkdir(parents=True, exist_ok=True)

    base_url = f"https://raw.githubusercontent.com/{REPO}/{COMMIT}"
    evidence_dir = output / "license-evidence"
    evidence_dir.mkdir(parents=True, exist_ok=True)
    evidence = {}
    evidence_text = {}
    for name, path in (("repository-license.asc", "LICENSE.asc"),
                       ("repository-readme.asc", "README.asc"),
                       ("repository-contributing.md", "CONTRIBUTING.md")):
        data, receipt = fetch(f"{base_url}/{path}")
        destination = evidence_dir / name
        destination.write_bytes(data)
        save(destination.with_suffix(destination.suffix + ".receipt.json"), receipt)
        evidence[name] = receipt
        evidence_text[name] = data.decode("utf-8-sig")
    if "CC BY-NC-SA 3.0" not in evidence_text["repository-license.asc"]:
        raise ValueError("Pinned repository license does not state CC BY-NC-SA 3.0")
    if "Pro Git" not in evidence_text["repository-readme.asc"] or "翻译" not in evidence_text["repository-readme.asc"]:
        raise ValueError("Pinned README does not establish the Chinese translation project")
    if "项目授权许可" not in evidence_text["repository-contributing.md"]:
        raise ValueError("Contribution terms do not link contributors' work to the repository license")

    partition = {
        "kind": "progit_chinese_validation_partition_r1",
        "status": "validation_role_fixed_before_text_download",
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "training_sources": [], "validation_sources": [REPO], "test_sources": [],
        "source_group_rule": "The pinned Pro Git Chinese translation repository is validation-only; no chapter from this source may enter training or test.",
        "source": {"repo": REPO, "commit": COMMIT, "role": "validation_only", "license": LICENSE,
                   "license_url": LICENSE_URL, "attribution": ATTRIBUTION,
                   "content_scope": "Chinese explanatory book prose only; code, commands, citations, diagrams, captions, lists, and third-party quotations excluded."},
        "training_started": False,
    }
    partition_path = output / "source-partition-r1.json"
    save(partition_path, partition)

    request = Request(f"https://api.github.com/repos/{REPO}/git/trees/{COMMIT}?recursive=1",
                      headers={"User-Agent": "PetLMResearch/1.0"})
    with urlopen(request, timeout=60) as response:
        tree = json.loads(response.read().decode("utf-8"))
    files = sorted(item["path"] for item in tree.get("tree", [])
                   if item.get("type") == "blob" and item["path"].startswith("book/") and item["path"].endswith(".asc"))
    selection = {"kind": "fixed_progit_chinese_validation_selection_r1",
                 "fixed_at_utc": datetime.now(timezone.utc).isoformat(),
                 "source_partition_sha256": digest(partition_path),
                 "documents": [{"repo": REPO, "commit": COMMIT, "path": path, "role": "validation_only",
                                "source_group": REPO, "license": LICENSE} for path in files]}
    selection_path = output / "source-selection-r1.json"
    save(selection_path, selection)
    save(output / "license-evidence-manifest-r1.json", {
        "kind": "progit_chinese_license_evidence_r1",
        "status": "pinned_repository_license_and_contributor_terms_verified",
        "interpretation": "At the pinned commit, LICENSE.asc states CC BY-NC-SA 3.0 Unported; README identifies the second-edition Simplified Chinese translation; CONTRIBUTING.md says pull-request work is provided under the project license. No current-version substitution is made.",
        "partition_sha256": digest(partition_path), "selection_sha256": digest(selection_path),
        "files": evidence, "body_scope": "The source repository is the project translation maintained in the Pro Git organization; prose is treated under the pinned repository license, with attribution and noncommercial/share-alike terms retained.",
        "bodies_downloaded_before_partition": False})

    base = project / "data/petlm/prepared-chinese-v26r1-strict"
    token_dir = project / "data/petlm/tokens-chinese-v26r1-strict-24k"
    parent_meta = json.loads((base / "clean-index.meta.json").read_text(encoding="utf-8"))
    token_meta = json.loads((token_dir / "manifest.json").read_text(encoding="utf-8"))
    if (checksum(base / "manifest.json") != parent_meta["snapshot_manifest_sha256"] or
            checksum(base / "clean-index.sqlite") != parent_meta["index_sha256"] or
            checksum(token_dir / "tokenizer.model") != token_meta["tokenizer_sha256"]):
        raise ValueError("Parent corpus, index, or tokenizer integrity check failed")
    tokenizer = spm.SentencePieceProcessor(model_proto=(token_dir / "tokenizer.model").read_bytes())

    history_files = [path for path in cycle.rglob("review.json") if path != output / "review.json"]
    historical, historical_rows = set(), 0
    for path in history_files:
        try:
            prior = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        for old in prior.get("rows", []):
            if old.get("human_decision") in ("pass", "fail", "reject") and old.get("text"):
                historical.update(fingerprints(old["text"]))
                historical_rows += 1

    raw_dir = output / "raw"
    candidates, documents, rejected = [], [], Counter()
    database = sqlite3.connect((base / "clean-index.sqlite").resolve().as_uri() + "?mode=ro", uri=True)
    try:
        for path in files:
            data, receipt = fetch(f"{base_url}/{path}")
            raw_path = raw_dir / path
            raw_path.parent.mkdir(parents=True, exist_ok=True)
            raw_path.write_bytes(data)
            save(raw_path.with_suffix(raw_path.suffix + ".receipt.json"), receipt)
            body = data.decode("utf-8-sig")
            documents.append({"repo": REPO, "commit": COMMIT, "path": path,
                              "origin": f"https://github.com/{REPO}/blob/{COMMIT}/{path}",
                              "history_url": f"https://github.com/{REPO}/commits/{COMMIT}/{path}",
                              "role": "validation_only", "license": LICENSE, "raw_path": str(raw_path.relative_to(output)),
                              "raw_sha256": receipt["sha256"], "bytes": len(data)})
            for block_index, block in enumerate(clean_blocks(body)):
                reason = quality_reason(block)
                if reason:
                    rejected[f"{reason}/{path}"] += 1
                    continue
                full_hash, prefix_hash = canonical_hashes(block)
                if database.execute("SELECT 1 FROM hashes WHERE full=? OR prefix=? LIMIT 1", (full_hash, prefix_hash)).fetchone():
                    rejected[f"parent_full_prefix/{path}"] += 1
                    continue
                if fingerprints(block) & historical:
                    rejected[f"historical_review_fingerprint/{path}"] += 1
                    continue
                ids = tokenizer.encode(block)
                if len(ids) + 1 > MAX_ROW_TOKENS:
                    rejected[f"oversize/{path}"] += 1
                    continue
                if tokenizer.unk_id() in ids or compact(tokenizer.decode(ids)) != compact(block):
                    rejected[f"tokenizer_roundtrip/{path}"] += 1
                    continue
                candidates.append({"id": full_hash, "source": REPO, "source_group": REPO,
                                   "text": block, "split": "validation", "split_group": f"{REPO}:{path}",
                                   "source_path": path, "origin": f"https://github.com/{REPO}/blob/{COMMIT}/{path}",
                                   "history_url": f"https://github.com/{REPO}/commits/{COMMIT}/{path}",
                                   "attribution": ATTRIBUTION, "license": LICENSE, "license_url": LICENSE_URL,
                                   "commit": COMMIT, "raw_sha256": receipt["sha256"], "block_index": block_index,
                                   "tokens_with_eos": len(ids) + 1, "human_review_status": "pending",
                                   "human_decision": None, "reviewer": None, "training_eligible": False})
    finally:
        database.close()

    unique, seen = [], set()
    for row in candidates:
        current = fingerprints(row["text"])
        if current & seen:
            rejected["candidate_fingerprint_duplicate"] += 1
            continue
        seen.update(current)
        unique.append(row)
    selected = []
    selected_per_document = Counter()
    for row in unique:
        if selected_per_document[row["source_path"]] >= 2:
            continue
        selected.append(row)
        selected_per_document[row["source_path"]] += 1
        if len(selected) >= MAX_ROWS:
            break
    token_count = sum(row["tokens_with_eos"] for row in selected)
    audit = {"status": "completed", "parent_full_prefix_check": "completed",
             "historical_review_fingerprint_check": "completed", "batch_fingerprint_check": "completed",
             "historical_review_files_checked": len(history_files), "historical_review_rows_checked": historical_rows,
             "candidate_rows_after_parent_and_history_dedup": len(candidates),
             "selected_rows": len(selected), "selected_validation_tokens_with_eos": token_count,
             "candidate_parent_overlap_rows_rejected": sum(v for k, v in rejected.items() if "parent_full_prefix" in k),
             "candidate_history_overlap_rows_rejected": sum(v for k, v in rejected.items() if "historical_review_fingerprint" in k),
             "candidate_batch_duplicate_rows_rejected": rejected["candidate_fingerprint_duplicate"],
             "rejected": dict(rejected)}
    save(output / "history-dedup-audit.json", audit)

    submit = len(selected) >= MIN_ROWS_FOR_SUBMISSION and token_count >= MIN_TOKENS_FOR_SUBMISSION
    if submit:
        review = {"status": "pending_human_review", "scope": "Only displayed sample rows are reviewable; unsampled candidates are not admitted.",
                  "source_roles_fixed_before_sampling": True, "parent_full_prefix_check": "completed",
                  "historical_review_fingerprint_check": "completed", "historical_review_files_checked": len(history_files),
                  "historical_review_rows_checked": historical_rows, "rows": selected}
        save(output / "review.json", review)
        lines = ["# Pro Git 简体中文独立验证候选审核批次 r1", "",
                 "用途仅限独立验证，不进入训练。固定项目仓库提交及其 CC BY-NC-SA 3.0 Unported 许可；仅保留中文说明正文，排除代码、命令、引用、图表、列表和第三方材料。", "",
                 f"历史人工审核 {historical_rows} 条、父模型全文/前缀索引及批次内均已查重。候选仍须逐条审核；未审核项目不计入已批准语料。", ""]
        for index, row in enumerate(selected, 1):
            lines += [f"## PROGIT-ZH-R1-{index:03d} · 独立验证", f"文件：{row['source_path']}",
                      f"来源：{row['origin']}", f"提交历史：{row['history_url']}",
                      f"署名：{ATTRIBUTION}", f"许可：{LICENSE} · {LICENSE_URL}", "", row["text"], "",
                      "人工结论：待审核", "审核人：", "理由：", ""]
        (output / "review.md").write_text("\n".join(lines), encoding="utf-8")

    manifest = {"kind": "progit_chinese_independent_validation_pilot_r1",
                "status": "pending_human_review" if submit else "screened_out_insufficient_standalone_candidates",
                "source_partition_sha256": digest(partition_path), "source_selection_sha256": digest(selection_path),
                "license_evidence_sha256": checksum(output / "license-evidence-manifest-r1.json"),
                "parent_manifest_sha256": checksum(base / "manifest.json"), "tokenizer_sha256": token_meta["tokenizer_sha256"],
                "source": {"repo": REPO, "commit": COMMIT, "role": "validation_only", "license": LICENSE},
                "documents": documents, "review_rows": len(selected), "candidate_validation_tokens_with_eos": token_count,
                "history_dedup_audit": audit, "rejected": dict(rejected), "human_review_completed": False,
                "candidate_pool_admitted": False, "training_ready": False, "training_started": False,
                "sft_allowed": False, "limitations": ["Technical book prose does not represent everyday dialogue.",
                "Candidates are not approved until individually reviewed.", "This is not a frozen blind benchmark."]}
    save(output / "manifest.json", manifest)

    relative = f"data/petlm/experiments/foundation-chinese-quality-cycle-r1/{BATCH}"
    if submit:
        readiness_path = cycle / "corpus-readiness-r1.json"
        readiness = json.loads(readiness_path.read_text(encoding="utf-8"))
        readiness.setdefault("pending_candidate_pilots", {})[BATCH] = {
            "path": f"{relative}/manifest.json", "review_path": f"{relative}/review.md", "source": REPO,
            "role": "validation_only", "rows": len(selected), "candidate_validation_tokens": token_count,
            "license": LICENSE, "status": "pending_human_review", "approved_tokens": 0, "training_started": False}
        readiness["updated_date"] = datetime.now(timezone.utc).date().isoformat()
        readiness["training_ready"] = False
        save(readiness_path, readiness)
        status_path = cycle / "cycle-status-r1.json"
        status = json.loads(status_path.read_text(encoding="utf-8"))
        status.update(status="validation_candidate_pending_review_corpus_not_ready",
                      foundation_training_allowed=False, sft_allowed=False)
        status.setdefault("candidate_pilots", {})[BATCH] = {
            "path": f"{relative}/manifest.json", "review_path": f"{relative}/review.md",
            "status": "pending_human_review", "training_source_groups": [],
            "independent_validation_source_groups": [REPO], "reviewed_rows": 0,
            "candidate_validation_rows": len(selected), "candidate_validation_tokens": token_count,
            "approved_train_rows": 0, "approved_train_tokens": 0, "approved_validation_rows": 0,
            "approved_validation_tokens": 0, "candidate_pool_admitted": False,
            "training_ready": False, "training_started": False}
        status.setdefault("artifacts", {})[BATCH] = {"path": f"{relative}/manifest.json",
                                                    "sha256": checksum(output / "manifest.json")}
        status["artifacts"]["corpus_readiness_audit"]["sha256"] = checksum(readiness_path)
        status["next_action"] = f"Review the {len(selected)} displayed Pro Git Chinese validation candidates in {relative}/review.md; candidates remain excluded until individually accepted. Training remains disabled."
        save(status_path, status)

    print(json.dumps({"status": manifest["status"],
                      "review_path": str(output / "review.md") if submit else None,
                      "batch_path": str(output), "documents_scanned": len(documents),
                      "review_rows": len(selected), "candidate_validation_tokens_with_eos": token_count,
                      "history_dedup_audit": audit, "submitted_for_review": submit,
                      "approved_tokens_added": 0, "training_started": False}, ensure_ascii=False))


if __name__ == "__main__":
    main()
