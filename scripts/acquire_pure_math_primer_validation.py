"""Acquire a pinned pure-mathematics Chinese validation pilot."""
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sqlite3
import sys
from urllib.parse import quote

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import sentencepiece as spm
from petlm.foundation_diagnostics import compact
from petlm.pretrain_increment import canonical_hashes
from petlm.run import checksum
from petlm.wikimedia_prose import fingerprints, normalize
from acquire_composing_programs_zh_validation import fetch, digest, save, quality_reason

REPO = "CacinieP/pure-mathematics-primer"
COMMIT = "3232e6239dda586e3feb4a31c565443a84b4a57b"
BATCH = "pure-math-primer-validation-r1"
LICENSE = "CC-BY-SA-4.0"
LICENSE_URL = "https://creativecommons.org/licenses/by-sa/4.0/"
ATTRIBUTION = "CacinieP/pure-mathematics-primer 作者与贡献者"
FILES = [
    "00-导读/01-数学全景地图.md", "00-导读/02-证明与学习方法.md",
    "01-主要分支/01-代数.md", "01-主要分支/02-数论.md",
    "01-主要分支/05-实分析.md", "01-主要分支/09-概率.md",
    "02-逻辑与基础/01-命题逻辑与证明.md", "02-逻辑与基础/04-可数性与无穷.md",
    "03-范畴论/01-对象态射与范畴.md", "03-范畴论/03-自然变换.md",
]
MAX_ROWS = 12


def main():
    project = Path(sys.argv[1]).resolve()
    ledger = Path(sys.argv[2]).resolve()
    cycle = ledger / "data/petlm/experiments/foundation-chinese-quality-cycle-r1"
    output = cycle / BATCH
    if (output / "manifest.json").exists():
        raise FileExistsError(output)
    output.mkdir(parents=True, exist_ok=True)

    partition = {"kind": "pure_math_primer_chinese_validation_partition_r1",
                 "status": "validation_role_fixed_before_text_download",
                 "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
                 "training_sources": [], "validation_sources": [REPO], "test_sources": [],
                 "source_group_rule": "This pinned Chinese mathematics textbook repository is validation-only and cannot be used for training.",
                 "source": {"repo": REPO, "commit": COMMIT, "role": "validation_only", "license": LICENSE,
                            "license_url": LICENSE_URL, "attribution": ATTRIBUTION, "files": FILES,
                            "content_scope": "Standalone Chinese explanatory prose and examples; links, tables, formulas, and code excluded."},
                 "training_started": False}
    partition_path = output / "source-partition-r1.json"
    save(partition_path, partition)
    selection_path = output / "source-selection-r1.json"
    save(selection_path, {"kind": "fixed_pure_math_primer_validation_selection_r1",
                          "fixed_at_utc": datetime.now(timezone.utc).isoformat(),
                          "source_partition_sha256": digest(partition_path),
                          "documents": [{"repo": REPO, "commit": COMMIT, "path": p,
                                         "role": "validation_only", "source_group": REPO,
                                         "license": LICENSE} for p in FILES]})

    base_url = f"https://raw.githubusercontent.com/{REPO}/{COMMIT}"
    evidence_dir = output / "license-evidence"
    evidence_dir.mkdir(exist_ok=True)
    evidence = {}
    for name, path in (("repository-license.txt", "LICENSE"), ("repository-readme.md", "README.md")):
        data, receipt = fetch(f"{base_url}/{path}")
        destination = evidence_dir / name
        destination.write_bytes(data)
        save(destination.with_suffix(destination.suffix + ".receipt.json"), receipt)
        evidence[name] = receipt
    license_text = (evidence_dir / "repository-license.txt").read_text(encoding="utf-8-sig")
    readme = (evidence_dir / "repository-readme.md").read_text(encoding="utf-8-sig")
    if "Attribution-ShareAlike 4.0 International" not in license_text or "正文采用" not in readme or "CC BY-SA 4.0" not in readme:
        raise ValueError("Repository license or正文许可范围 could not be verified")
    save(output / "license-evidence-manifest-r1.json", {
        "kind": "pure_math_primer_license_evidence_r1",
        "status": "repository_and_prose_cc_by_sa_verified",
        "interpretation": "The pinned repository LICENSE is CC BY-SA 4.0 and README states that the正文 is released under the same license; external references and third-party material remain excluded.",
        "partition_sha256": digest(partition_path), "selection_sha256": digest(selection_path),
        "files": evidence, "bodies_downloaded_before_partition": False})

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

    documents, rejected, candidates = [], Counter(), []
    raw_dir = output / "raw"
    for path in FILES:
        data, receipt = fetch(f"{base_url}/{quote(path)}")
        raw_path = raw_dir / path
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        raw_path.write_bytes(data)
        save(raw_path.with_suffix(raw_path.suffix + ".receipt.json"), receipt)
        document = {"repo": REPO, "commit": COMMIT, "path": path, "role": "validation_only",
                    "source_group": REPO, "license": LICENSE, "title": Path(path).stem,
                    "origin": f"https://github.com/{REPO}/blob/{COMMIT}/{quote(path)}",
                    "history_url": f"https://github.com/{REPO}/commits/{COMMIT}/{quote(path)}",
                    "attribution": ATTRIBUTION, "raw_path": str(raw_path.relative_to(output)),
                    "raw_sha256": receipt["sha256"], "bytes": len(data)}
        documents.append(document)
        markdown = data.decode("utf-8-sig")
        blocks = re.split(r"\n\s*\n+", re.sub(r"^---\s*$.*?^---\s*$", " ", markdown, flags=re.S | re.M))
        blocks = [re.sub(r"```.*?```|~~~.*?~~~", " ", b, flags=re.S) for b in blocks]
        for block_index, block in enumerate(blocks):
            text = normalize(re.sub(r"\s+", " ", block.strip()))
            text = re.sub(r"(?<=[\u3400-\u9fff])\s+(?=[\u3400-\u9fff])", "", text)
            reason = quality_reason(text)
            if reason:
                rejected[f"{reason}/{path}"] += 1
                continue
            if re.search(r"\$[^$]+\$|\\\(|\\\)|\\begin\{|\\end\{|\[[^\]]+\]\([^)]*\)", text):
                rejected[f"formula_or_link/{path}"] += 1
                continue
            full_hash, prefix_hash = canonical_hashes(text)
            db = sqlite3.connect((base / "clean-index.sqlite").resolve().as_uri() + "?mode=ro", uri=True)
            try:
                parent_hit = db.execute("SELECT 1 FROM hashes WHERE full=? OR prefix=? LIMIT 1", (full_hash, prefix_hash)).fetchone()
            finally:
                db.close()
            if parent_hit:
                rejected["parent_full_prefix"] += 1
                continue
            if fingerprints(text) & historical:
                rejected["historical_review_fingerprint"] += 1
                continue
            encoded = tokenizer.encode(text)
            if tokenizer.unk_id() in encoded or compact(tokenizer.decode(encoded)) != compact(text):
                rejected["tokenizer_roundtrip"] += 1
                continue
            candidates.append({"id": full_hash, "source": REPO, "source_group": REPO, "text": text,
                               "split": "validation", "split_group": f"{REPO}:{path}", "source_path": path,
                               "title": document["title"], "origin": document["origin"], "history_url": document["history_url"],
                               "attribution": ATTRIBUTION, "license": LICENSE, "license_url": LICENSE_URL,
                               "commit": COMMIT, "raw_sha256": receipt["sha256"], "block_index": block_index,
                               "tokens_with_eos": len(encoded) + 1, "human_review_status": "pending",
                               "human_decision": None, "reviewer": None, "training_eligible": False})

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
    lines = ["# 中文纯数学入门独立验证候选审核批次 r1", "",
             "用途仅限独立验证，不进入训练。固定 CacinieP/pure-mathematics-primer 提交；仓库 LICENSE 与 README 均明确正文采用 CC BY-SA 4.0。只保留可独立理解的中文说明，排除公式、链接、标题、列表和上下文依赖句。",
             f"已对父模型全文/前缀索引和 {historical_rows} 条已有明确审核结论的历史样本进行排重；展示候选仍须逐条审核。", ""]
    for index, row in enumerate(selected, 1):
        lines += [f"## PURE-MATH-R1-{index:03d} · 独立验证", f"文件：{row['source_path']}", f"标题：{row['title']}",
                  f"来源：{row['origin']}", f"作者历史：{row['history_url']}", f"署名：{ATTRIBUTION}",
                  f"许可：{LICENSE} · {LICENSE_URL}", "", row["text"], "", "人工结论：待审核", "审核人：", "理由：", ""]
    (output / "review.md").write_text("\n".join(lines), encoding="utf-8")

    token_count = sum(row["tokens_with_eos"] for row in selected)
    audit = {"status": "completed", "historical_review_files_checked": len(history_files),
             "historical_review_rows_checked": historical_rows, "candidate_rows_after_parent_and_history_dedup": len(candidates),
             "candidate_parent_overlap_rows_rejected": rejected.get("parent_full_prefix", 0),
             "candidate_history_overlap_rows_rejected": rejected.get("historical_review_fingerprint", 0),
             "candidate_batch_duplicate_rows_rejected": rejected.get("candidate_fingerprint_duplicate", 0)}
    save(output / "history-dedup-audit.json", audit)
    manifest = {"kind": "pure_math_primer_independent_validation_pilot_r1", "status": "pending_human_review",
                "source_partition_sha256": digest(partition_path), "source_selection_sha256": digest(selection_path),
                "license_evidence_sha256": checksum(output / "license-evidence-manifest-r1.json"),
                "parent_manifest_sha256": checksum(base / "manifest.json"), "tokenizer_sha256": token_meta["tokenizer_sha256"],
                "source": {"repo": REPO, "commit": COMMIT, "role": "validation_only", "license": LICENSE},
                "documents": documents, "review_rows": len(selected), "candidate_validation_tokens_with_eos": token_count,
                "history_dedup_audit": audit, "rejected": dict(rejected), "human_review_completed": False,
                "candidate_pool_admitted": False, "training_ready": False, "training_started": False, "sft_allowed": False,
                "limitations": ["Mathematical exposition is not daily dialogue.", "Rows are not approved until individually reviewed.", "This is not a frozen blind benchmark."]}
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
    status["next_action"] = f"Review the {len(selected)} displayed pure mathematics Chinese validation candidates in {relative}/review.md; candidates remain excluded from approved totals until individually accepted. Foundation training and SFT remain disabled."
    save(status_path, status)
    print(json.dumps({"status": "pending_human_review", "review_path": str(output / "review.md"), "review_rows": len(selected),
                      "candidate_validation_tokens_with_eos": token_count, "history_dedup_audit": audit,
                      "rejected": dict(rejected), "approved_tokens_added": 0, "training_started": False}, ensure_ascii=False))


if __name__ == "__main__":
    main()
