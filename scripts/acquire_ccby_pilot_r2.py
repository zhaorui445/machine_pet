"""Fix source split, verify text licenses, and screen a small Chinese CC BY pilot."""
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


ROOT = "https://raw.githubusercontent.com"
SOURCES = [
    {
        "repo": "Powfu-zwx/BreakRL", "commit": "7e23b02be4a908de8a488aca11443da3b2d5f0fb",
        "role": "train_only", "license_path": "LICENSE-CC-BY-4.0",
        "license_url": "https://creativecommons.org/licenses/by/4.0/",
        "attribution": "BreakRL contributors",
        "files": ["book/notes/mdp/mdp.tex", "book/notes/multi-armed-bandit/multi-armed-bandit.tex",
                  "book/notes/dqn/dqn.tex", "book/notes/actor-critic/actor-critic.tex",
                  "book/notes/policy-gradient/policy-gradient.tex", "book/notes/ppo/ppo.tex",
                  "book/notes/sac/sac.tex", "book/notes/decision-transformer/decision-transformer.tex",
                  "book/notes/model-based-rl/model-based-rl.tex", "book/notes/temporal-difference-learning/temporal-difference-learning.tex",
                  "book/notes/offline-rl/offline-rl.tex", "book/notes/rlhf/rlhf.tex",
                  "book/offline-rl-text.md", "book/failure-atlas.md"],
    },
    {
        "repo": "IntroToProgramming/IntroductionToProgramming", "commit": "93a92e3f643ed661541d25ce0cb232969e0d8f3d",
        "role": "validation_only", "license_path": "LICENSE",
        "license_url": "https://creativecommons.org/licenses/by/4.0/",
        "attribution": "Introduction to Programming contributors",
        "files": ["docs/chapters/ch01_environment.md", "docs/chapters/ch02_computation.md",
                  "docs/chapters/ch03_procedure.md", "docs/chapters/ch04_encoding.md",
                  "docs/chapters/ch05_sequence.md", "docs/chapters/ch06_data.md",
                  "docs/chapters/ch07_state.md", "docs/chapters/ch08_reference.md",
                  "docs/chapters/ch09_closure.md", "docs/chapters/ch10_object.md",
                  "docs/chapters/ch11_concurrency.md", "docs/guides/browser-devtools.md",
                  "docs/guides/nodejs.md", "docs/guides/typescript.md", "docs/guides/vscode.md"],
    },
]
MAX_PER_SOURCE = 14
END = re.compile(r"[。！？!?\.][”’」』）)\"]*$")
MARKDOWN_UNSAFE = re.compile(r"```|~~~|^\s*(?:[-*+] |\d+[.)] |>|\|)|!\[|https?://|\{\{|<[^>]+>", re.M)
LATEX_UNSAFE = re.compile(r"\\|[$%{}&_^]|\\begin|\\end|\\cite|\\ref|\\label")


def digest_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def get(url: str):
    request = Request(url, headers={"User-Agent": "PetLMResearch/1.0 (pinned license-compatible corpus screening)"})
    with urlopen(request, timeout=45) as response:
        data = response.read()
        receipt = {"url": url, "final_url": response.geturl(), "http_status": response.status,
                   "retrieved_at_utc": datetime.now(timezone.utc).isoformat(), "bytes": len(data),
                   "sha256": digest_bytes(data)}
    if receipt["http_status"] != 200:
        raise ValueError(f"Unexpected HTTP status {receipt['http_status']}: {url}")
    return data, receipt


def split_markdown(text: str):
    blocks, current, fenced = [], [], False
    for line in text.splitlines():
        if re.match(r"^\s*(```|~~~)", line):
            if current:
                blocks.append("\n".join(current)); current = []
            blocks.append(""); fenced = not fenced
            continue
        if fenced:
            continue
        if not line.strip() or line.startswith("#"):
            if current:
                blocks.append("\n".join(current)); current = []
            blocks.append("")
        else:
            current.append(line)
    if current:
        blocks.append("\n".join(current))
    for block in blocks:
        if MARKDOWN_UNSAFE.search(block):
            continue
        text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", block)
        text = re.sub(r"[*_]{1,3}", "", text)
        text = normalize(re.sub(r"\s+", " ", text))
        if text:
            yield text


def split_tex(text: str):
    text = re.sub(r"(?m)^\s*%.*$", "", text)
    for block in re.split(r"\n\s*\n+", text):
        value = block.strip()
        if not value or re.search(r"\\begin\{(?:itemize|enumerate|description|align|gather|equation|array|tabular)", value):
            continue
        value = re.sub(r"\\cite(?:\[[^\]]*\])?\{[^{}]*\}|\\index(?:\[[^\]]*\])?\{[^{}]*\}", "", value)
        value = re.sub(r"\\(?:label|ref|eqref|pageref)\{[^{}]*\}", "", value)
        value = re.sub(r"\\(?:emph|textbf|textit|underline|textrm|textsf|texttt|mbox)\{([^{}]*)\}", r"\1", value)
        value = re.sub(r"\$[^$\n]*\$", "", value)
        value = value.replace("``", "“").replace("''", "”")
        value = re.sub(r"\\(?:smallskip|medskip|bigskip|noindent|par)\b", "", value)
        value = re.sub(r"\\[A-Za-z@]+\*?(?:\[[^\]]*\])?", "", value).replace("\\", " ")
        if LATEX_UNSAFE.search(value) or re.search(r"[\[\]<>]|https?://|www\.", value):
            continue
        value = normalize(re.sub(r"\s+", " ", value))
        if value:
            yield value


def quality_reason(text: str):
    if not 100 <= len(text) <= 2800:
        return "length"
    if MARKDOWN_UNSAFE.search(text) or LATEX_UNSAFE.search(text) or "\ufffd" in text:
        return "markup_or_replacement"
    if any(pattern.search(text) for pattern in (PHONE, EMAIL, CN_ID, CARD, PRIVATE_DETAIL)):
        return "personal_or_contact_pattern"
    norm = compact(text)
    if len(re.findall(r"[\u3400-\u9fff]", norm)) / max(1, len(norm)) < .65:
        return "low_chinese_ratio"
    if len(re.findall(r"[。！？!?\. ]", text)) < 2 or not END.search(text):
        return "incomplete_sentences"
    if re.search(r"(?:的的|了了|。。|，，|,,|\.\.)", text):
        return "obvious_text_defect"
    if re.search(r"(如下|以下代码|上图|下图|见图|上述|本节|上一节|下一节|本章|本文证明)", text[:100]):
        return "context_dependent"
    return None


def main():
    project = Path(sys.argv[1]).resolve()
    output = project / "data/petlm/experiments/foundation-chinese-quality-cycle-r1/github-ccby-pilot-r2b"
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)

    # Freeze publisher roles and the exact document list before retrieving text.
    partition = {
        "kind": "source_disjoint_ccby_partition_r2b", "status": "roles_fixed_before_text_download",
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "training_sources": [SOURCES[0]["repo"]], "validation_sources": [SOURCES[1]["repo"]],
        "source_group_rule": "One GitHub organization/repository is an indivisible group; no source crosses train and validation.",
        "sources": [{k: s[k] for k in ("repo", "commit", "role", "license_path", "license_url", "attribution", "files")} for s in SOURCES],
        "training_started": False,
    }
    partition_path = output / "source-partition-r2.json"
    write_json(partition_path, partition)
    selection = {"kind": "fixed_document_selection_r2b", "fixed_at_utc": datetime.now(timezone.utc).isoformat(),
                 "source_partition_sha256": digest(partition_path),
                 "documents": [{"repo": s["repo"], "commit": s["commit"], "path": path,
                               "role": s["role"], "source_group": s["repo"], "license": "CC-BY-4.0"}
                              for s in SOURCES for path in s["files"]]}
    selection_path = output / "source-selection-r2.json"
    write_json(selection_path, selection)

    evidence_dir = output / "license-evidence"
    license_receipts = {}
    for source in SOURCES:
        prefix = f"{ROOT}/{source['repo']}/{source['commit']}"
        for path, out_name in ((source["license_path"], "text-license.txt"), ("README.md", "README.md")):
            data, receipt = get(f"{prefix}/{path}")
            target = evidence_dir / source["repo"].replace("/", "__") / out_name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            write_json(target.with_suffix(target.suffix + ".receipt.json"), receipt)
            if out_name == "text-license.txt" and b"Attribution 4.0 International" not in data:
                raise ValueError(f"Expected CC BY 4.0 text license not found: {source['repo']}/{path}")
            license_receipts[f"{source['repo']}/{path}"] = receipt
    write_json(output / "license-evidence-manifest-r2.json", {
        "kind": "pinned_text_license_evidence_r2b", "status": "cc_by_4_0_text_license_files_verified",
        "partition_sha256": digest(partition_path), "selection_sha256": digest(selection_path),
        "files": license_receipts, "text_bodies_downloaded_before_partition": False,
    })

    raw_dir = output / "raw"
    downloaded = []
    for doc in selection["documents"]:
        url = f"{ROOT}/{doc['repo']}/{doc['commit']}/{doc['path']}"
        data, receipt = get(url)
        target = raw_dir / doc["repo"].replace("/", "__") / doc["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        write_json(target.with_suffix(target.suffix + ".receipt.json"), receipt)
        downloaded.append({**doc, "origin": f"https://github.com/{doc['repo']}/blob/{doc['commit']}/{doc['path']}",
                           "history_url": f"https://github.com/{doc['repo']}/commits/{doc['commit']}/{doc['path']}",
                           "raw_path": str(target.relative_to(output)), "raw_sha256": receipt["sha256"],
                           "bytes": len(data)})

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
            text = (output / doc["raw_path"]).read_text(encoding="utf-8")
            blocks = split_tex(text) if doc["path"].endswith(".tex") else split_markdown(text)
            for index, prose in enumerate(blocks):
                reason = quality_reason(prose)
                if reason:
                    rejected[f"{doc['repo']}/{reason}"] += 1
                    continue
                full, prefix = canonical_hashes(prose)
                if db.execute("SELECT 1 FROM hashes WHERE full=? OR prefix=? LIMIT 1", (full, prefix)).fetchone():
                    rejected[f"{doc['repo']}/parent_full_prefix_overlap"] += 1
                    continue
                ids = tokenizer.encode(prose)
                if tokenizer.unk_id() in ids or compact(tokenizer.decode(ids)) != compact(prose):
                    rejected[f"{doc['repo']}/tokenizer_roundtrip"] += 1
                    continue
                candidates.append({"id": full, "source": doc["repo"], "source_group": doc["source_group"],
                    "text": prose, "split": "train" if doc["role"] == "train_only" else "validation",
                    "split_group": doc["source_group"] + ":" + doc["path"], "source_path": doc["path"],
                    "origin": doc["origin"], "history_url": doc["history_url"],
                    "attribution": next(s["attribution"] for s in SOURCES if s["repo"] == doc["repo"]),
                    "license": "CC-BY-4.0", "license_url": "https://creativecommons.org/licenses/by/4.0/",
                    "commit": doc["commit"], "raw_sha256": doc["raw_sha256"], "block_index": index,
                    "tokens_with_eos": len(ids) + 1, "human_review_status": "pending",
                    "human_decision": None, "reviewer": None, "training_eligible": False})
    finally:
        db.close()

    unique, seen = [], set()
    for row in sorted(candidates, key=lambda r: (r["split"], r["source"], r["source_path"], r["id"])):
        fp = fingerprints(row["text"])
        if seen & fp:
            rejected[f"{row['source']}/candidate_fingerprint_duplicate"] += 1
            continue
        seen.update(fp)
        unique.append(row)
    sampled = []
    for source in SOURCES:
        rows = sorted((r for r in unique if r["source"] == source["repo"]), key=lambda r: (r["source_path"], r["id"]))
        groups = {}
        for row in rows:
            groups.setdefault(row["source_path"], []).append(row)
        take = 0
        for n in range(max((len(group) for group in groups.values()), default=0)):
            for group in groups.values():
                if n < len(group) and take < MAX_PER_SOURCE:
                    sampled.append(group[n]); take += 1
    if not sampled or {row["split"] for row in sampled} != {"train", "validation"}:
        raise ValueError("Both fixed source groups must contribute eligible prose")

    review = {"status": "pending_human_review", "scope": "Only the displayed bounded sample is reviewable; unsampled candidates are not admitted.",
              "source_roles_fixed_before_sampling": True,
              "parent_full_prefix_overlap_check": "completed against parent train/validation/test clean index",
              "rows": sampled}
    write_json(output / "review.json", review)
    lines = ["# 新发布者中文 CC BY 4.0 材料审核批次 r2b", "",
        "分区在正文下载前固定：BreakRL 仅训练；IntroductionToProgramming 仅独立验证。两者为不同发布者/仓库组。",
        "BreakRL 只取书本文字许可文件所覆盖的中文章节，不取 MIT 许可的代码；编程教材只取固定提交中的中文章节。",
        "已检查父模型索引全文/前缀重叠，完成候选内部文本指纹去重。逐条审核语言自然度、语义完整、事实、隐私、第三方内容与署名。", ""]
    for i, row in enumerate(sampled, 1):
        lines.extend([f"## CCBY-R2-{i:03d} · {row['source']} · {row['split']}",
                      f"文件：{row['source_path']}", f"来源：{row['origin']}", f"作者历史：{row['history_url']}",
                      f"署名：{row['attribution']}", f"许可：{row['license']} · {row['license_url']}", "",
                      row["text"], "", "人工结论：待审核", "审核人：", "理由：", ""])
    (output / "review.md").write_text("\n".join(lines), encoding="utf-8")
    counts, token_counts = Counter(), Counter()
    for row in sampled:
        key = f"{row['source']}/{row['split']}"
        counts[key] += 1; token_counts[key] += row["tokens_with_eos"]
    manifest = {
        "kind": "github_ccby_chinese_pilot_r2b", "status": "pending_human_review",
        "source_partition_sha256": digest(partition_path), "source_selection_sha256": digest(selection_path),
        "license_evidence_sha256": checksum(output / "license-evidence-manifest-r2.json"),
        "parent_manifest_sha256": checksum(base / "manifest.json"), "tokenizer_sha256": tokenizer_meta["tokenizer_sha256"],
        "source_partition": partition, "documents": downloaded, "counts": dict(counts),
        "tokens_with_eos": dict(token_counts), "candidate_rows_before_bound": len(unique),
        "review_rows": len(sampled), "rejected": dict(rejected), "human_review_completed": False,
        "training_ready": False, "training_started": False, "sft_allowed": False,
        "limitations": ["This is technical educational prose, not daily dialogue.",
            "The sample is not a frozen blind benchmark.",
            "Human approval applies only to displayed rows; unsampled rows remain unreviewed.",
            "CC BY compatibility does not establish linguistic quality or factual accuracy."],
    }
    write_json(output / "manifest.json", manifest)
    print(json.dumps({"status": manifest["status"], "review_rows": len(sampled), "counts": dict(counts),
        "tokens_with_eos": dict(token_counts), "candidate_rows_before_bound": len(unique),
        "rejected": dict(rejected), "training_started": False}, ensure_ascii=False))


if __name__ == "__main__":
    main()
