"""Acquire a small, source-isolated CC BY 4.0 original-course validation pilot."""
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


REPO = "ansonli-dev/ai-native-sdlc-blueprint"
COMMIT = "ffc8ef2c4108cedf89cc399ad5ac73eecd6017d6"
LICENSE_PATH = "LICENSE"
NOTICE_PATH = "THIRD_PARTY_NOTICES.md"
ATTRIBUTION = "AI Native SDLC Blueprint contributors"
LICENSE_URL = "https://creativecommons.org/licenses/by/4.0/"
FILES = [
    "curriculum/v5.1/slides/specs/knowledge/s2-teaching-flow-plan.md",
    "curriculum/v5.1/slides/specs/knowledge/s3-teaching-flow-plan.md",
    "curriculum/v5.1/slides/specs/knowledge/s4-teaching-flow-plan.md",
]
MAX_ROWS = 14
END = re.compile(r"[。！？!?][”’」』）)\"]*$")
STRUCTURE = re.compile(r"^\s*(?:#{1,6}\s|[-*+]\s|\d+[.)]\s|>|\||```|~~~)|!\[|https?://|www\.|\[[^\]]+\]\(", re.M)
RIGHTS = re.compile(r"来源|出处|引用|改编自|原文|原图|第三方|Anthropic|OpenAI|NASA|DORA|MIT License|参考链接")
CONTENT = re.compile(r"自杀|自残|自伤|处方|服药|诊断|感染|癌症|赌博|博彩|枪支|弹药|爆炸物|色情|个人邮箱|手机号")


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


write_json = save


def fetch(url: str):
    req = Request(url, headers={"User-Agent": "PetLMResearch/1.0 (CC BY text validation source screening)"})
    with urlopen(req, timeout=40) as response:
        data = response.read()
        receipt = {"url": url, "final_url": response.geturl(), "http_status": response.status,
                   "retrieved_at_utc": datetime.now(timezone.utc).isoformat(), "bytes": len(data), "sha256": sha(data)}
    if receipt["http_status"] != 200:
        raise ValueError(f"Unexpected HTTP status for {url}: {receipt['http_status']}")
    return data, receipt


def quality_reason(text: str):
    if not 110 <= len(text) <= 1800:
        return "length"
    if STRUCTURE.search(text) or "\ufffd" in text:
        return "markup_or_link"
    if RIGHTS.search(text):
        return "third_party_or_citation_context"
    if CONTENT.search(text) or any(p.search(text) for p in (PHONE, EMAIL, CN_ID, CARD, PRIVATE_DETAIL)):
        return "privacy_or_out_of_scope"
    normalized = compact(text)
    if len(re.findall(r"[\u3400-\u9fff]", normalized)) / max(1, len(normalized)) < .70:
        return "low_chinese_ratio"
    if len(re.findall(r"[。！？!?]", text)) < 2 or not END.search(text):
        return "incomplete_sentences"
    if re.search(r"(?:的的|了了|。。|，，|,,|\.\.)", text):
        return "obvious_text_defect"
    if re.match(r"^(?:以上|上述|下图|上图|如图|本页|本课|本章|下一页|接下来|因此|此外|但是)", text):
        return "context_dependent"
    return None


def main():
    project = Path(sys.argv[1]).resolve()
    output = project / "data/petlm/experiments/foundation-chinese-quality-cycle-r1/github-ccby-pilot-r3"
    if (output / "manifest.json").exists():
        raise FileExistsError(output)
    output.mkdir(parents=True, exist_ok=True)
    base_url = f"https://raw.githubusercontent.com/{REPO}/{COMMIT}"

    # Fix validation-only role and exact files before downloading lesson text.
    partition = {
        "kind": "source_disjoint_ccby_validation_partition_r3",
        "status": "validation_role_fixed_before_text_download",
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "training_sources": [], "validation_sources": [REPO], "test_sources": [],
        "source_group_rule": "The whole repository/author group is validation-only and cannot be used for training.",
        "source": {"repo": REPO, "commit": COMMIT, "role": "validation_only",
                   "license_path": LICENSE_PATH, "notice_path": NOTICE_PATH,
                   "license": "CC-BY-4.0", "attribution": ATTRIBUTION,
                   "files": FILES, "content_scope": "Original course lesson-planning prose only; third-party quoted/source-linked passages excluded."},
        "training_started": False,
    }
    partition_path = output / "source-partition-r3.json"
    save(partition_path, partition)
    selection = {"kind": "fixed_validation_document_selection_r3", "fixed_at_utc": datetime.now(timezone.utc).isoformat(),
                 "source_partition_sha256": digest(partition_path),
                 "documents": [{"repo": REPO, "commit": COMMIT, "path": path, "role": "validation_only",
                               "source_group": REPO, "license": "CC-BY-4.0"} for path in FILES]}
    selection_path = output / "source-selection-r3.json"
    save(selection_path, selection)

    evidence_dir = output / "license-evidence"
    evidence = {}
    for name, path in (("text-license.txt", LICENSE_PATH), ("third-party-notices.md", NOTICE_PATH), ("README.md", "README.md")):
        data, receipt = fetch(f"{base_url}/{path}")
        dest = evidence_dir / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        save(dest.with_suffix(dest.suffix + ".receipt.json"), receipt)
        if name == "text-license.txt" and b"Attribution 4.0 International" not in data:
            raise ValueError("Text license evidence does not state CC BY 4.0")
        if name == "third-party-notices.md" and b"Original course text" not in data and "原创课程文字".encode() not in data:
            raise ValueError("Third-party notice does not establish course-text license scope")
        evidence[name] = receipt
    save(output / "license-evidence-manifest-r3.json", {
        "kind": "source_text_license_evidence_r3", "status": "original_course_text_cc_by_4_0_verified",
        "partition_sha256": digest(partition_path), "selection_sha256": digest(selection_path),
        "files": evidence, "article_bodies_downloaded_before_partition": False,
    })

    raw_dir = output / "raw"
    downloaded = []
    for doc in selection["documents"]:
        data, receipt = fetch(f"{base_url}/{doc['path']}")
        path = raw_dir / doc["path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        save(path.with_suffix(path.suffix + ".receipt.json"), receipt)
        downloaded.append({**doc, "origin": f"https://github.com/{REPO}/blob/{COMMIT}/{doc['path']}",
            "history_url": f"https://github.com/{REPO}/commits/{COMMIT}/{doc['path']}",
            "raw_path": str(path.relative_to(output)), "raw_sha256": receipt["sha256"], "bytes": len(data)})

    base = project / "data/petlm/prepared-chinese-v26r1-strict"
    tokens = project / "data/petlm/tokens-chinese-v26r1-strict-24k"
    parent = json.loads((base / "manifest.json").read_text(encoding="utf-8"))
    parent_index = json.loads((base / "clean-index.meta.json").read_text(encoding="utf-8"))
    if checksum(base / "manifest.json") != parent_index["snapshot_manifest_sha256"] or checksum(base / "clean-index.sqlite") != parent_index["index_sha256"]:
        raise ValueError("Parent corpus/index integrity check failed")
    tokenizer_meta = json.loads((tokens / "manifest.json").read_text(encoding="utf-8"))
    if checksum(tokens / "tokenizer.model") != tokenizer_meta["tokenizer_sha256"]:
        raise ValueError("Tokenizer integrity check failed")
    tokenizer = spm.SentencePieceProcessor(model_proto=(tokens / "tokenizer.model").read_bytes())
    db = sqlite3.connect((base / "clean-index.sqlite").resolve().as_uri() + "?mode=ro", uri=True)
    candidates, rejected = [], Counter()
    try:
        for doc in downloaded:
            source_text = (output / doc["raw_path"]).read_text(encoding="utf-8")
            for index, block in enumerate(re.split(r"\n\s*\n+", source_text)):
                if not block.strip():
                    continue
                if STRUCTURE.search(block) or "https://" in block or "http://" in block:
                    rejected[f"structure/{doc['path']}"] += 1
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
                encoded = tokenizer.encode(text)
                if tokenizer.unk_id() in encoded or compact(tokenizer.decode(encoded)) != compact(text):
                    rejected[f"tokenizer_roundtrip/{doc['path']}"] += 1
                    continue
                candidates.append({"id": full, "source": REPO, "source_group": REPO, "text": text,
                    "split": "validation", "split_group": REPO + ":" + doc["path"], "source_path": doc["path"],
                    "origin": doc["origin"], "history_url": doc["history_url"], "attribution": ATTRIBUTION,
                    "license": "CC-BY-4.0", "license_url": LICENSE_URL, "commit": COMMIT,
                    "raw_sha256": doc["raw_sha256"], "block_index": index,
                    "tokens_with_eos": len(encoded) + 1, "human_review_status": "pending",
                    "human_decision": None, "reviewer": None, "training_eligible": False})
    finally:
        db.close()

    # Remove repeated candidate text within this publisher before historical checks.
    unique, seen = [], set()
    for row in candidates:
        fp = fingerprints(row["text"])
        if seen & fp:
            rejected["candidate_fingerprint_duplicate"] += 1
            continue
        seen.update(fp)
        unique.append(row)

    review_path = output / "review.json"
    review = {"status": "pending_human_review", "scope": "Only displayed sample rows are reviewable; unsampled candidates are not admitted.",
              "source_roles_fixed_before_sampling": True, "parent_full_prefix_check": "completed", "rows": unique[:MAX_ROWS]}
    review_rows = review["rows"]
    write_json(review_path, review)
    lines = ["# 新增独立验证发布者 CC BY 4.0 审核批次 r3", "",
        "本仓库仅固定为验证来源，不进入训练。许可证与第三方声明明确：原创课程文字为 CC BY 4.0，外部图片及上游材料保留各自许可。",
        "只选 S2–S4 原创教学文字规划；带链接、来源注记、表格、列表、图示说明、引用或上下文依赖的段落均排除。",
        "已对父模型 train/validation/test 索引做全文和前缀排重，并将与历史审核文本重叠的内容在展示前排除。逐条审核语法、自然度、事实、隐私与署名。", ""]
    for i, row in enumerate(review_rows, 1):
        lines.extend([f"## CCBY-R3-{i:03d} · 独立验证", f"文件：{row['source_path']}",
            f"来源：{row['origin']}", f"作者历史：{row['history_url']}", f"署名：{ATTRIBUTION}",
            f"许可：CC BY 4.0 · {LICENSE_URL}", "", row["text"], "", "人工结论：待审核", "审核人：", "理由：", ""])
    (output / "review.md").write_text("\n".join(lines), encoding="utf-8")

    counts = {"validation": len(review_rows)}
    token_count = sum(int(row["tokens_with_eos"]) for row in review_rows)
    manifest = {"kind": "github_ccby_independent_validation_pilot_r3", "status": "pending_human_review",
        "source_partition_sha256": digest(partition_path), "source_selection_sha256": digest(selection_path),
        "license_evidence_sha256": checksum(output / "license-evidence-manifest-r3.json"),
        "parent_manifest_sha256": checksum(base / "manifest.json"), "tokenizer_sha256": tokenizer_meta["tokenizer_sha256"],
        "source": {"repo": REPO, "commit": COMMIT, "role": "validation_only", "license": "CC-BY-4.0"},
        "documents": downloaded, "candidate_rows_before_history_dedup": len(unique),
        "review_rows": len(review_rows), "candidate_validation_tokens_with_eos": token_count,
        "counts": counts, "rejected": dict(rejected), "historical_review_fingerprint_audit": {"status": "pending"},
        "human_review_completed": False, "candidate_pool_admitted": False,
        "training_ready": False, "training_started": False, "sft_allowed": False,
        "limitations": ["Educational course-planning prose is not daily dialogue.",
            "The sample is not a frozen blind benchmark.",
            "Human approval applies only to displayed rows; unsampled candidates remain unreviewed.",
            "Repository license does not license third-party assets, which were excluded from candidate text."],
    }
    save(output / "manifest.json", manifest)
    print(json.dumps({"status": manifest["status"], "review_rows": len(review_rows),
        "candidate_validation_tokens_with_eos": token_count, "candidate_rows_before_history_dedup": len(unique),
        "rejected": dict(rejected), "training_started": False}, ensure_ascii=False))


if __name__ == "__main__":
    main()
