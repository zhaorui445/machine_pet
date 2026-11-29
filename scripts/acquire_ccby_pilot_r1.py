"""Acquire and screen a fixed, source-disjoint CC BY 4.0 Chinese prose pilot."""
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import sys
import urllib.request
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import sentencepiece as spm

from petlm.pretrain_increment import canonical_hashes, PHONE, EMAIL, CN_ID, CARD, PRIVATE_DETAIL
from petlm.wikimedia_prose import fingerprints, normalize
from petlm.foundation_diagnostics import compact
from petlm.run import checksum


SELECTION = {
    "wenweili/AlJabr-1": ["chapter1.tex", "chapter2.tex", "chapter3.tex"],
    "xagr/GRAVITY": ["chpt/chpt01.tex", "chpt/chpt02.tex", "chpt/chpt03.tex"],
    "bfenetworks/bfe-book": [
        "README-CN.md", "background/what-is-bfe.md", "design/ideas/ideas.md",
        "design/configuration/configuration.md", "develop/how_to_write_module/how_to_write_module.md",
    ],
}
MAX_PER_SOURCE = 12
MIN_CHARS = 100
MAX_CHARS = 2800
END = re.compile(r"[。！？!?\.][”’」』）)\"]*$")
LATEX_UNSAFE = re.compile(r"\\|[$%{}&_^]|\\begin|\\end|\\cite|\\ref|\\label")
MARKDOWN_UNSAFE = re.compile(r"```|~~~|^\s*(?:[-*+] |\d+[.)] |>|\|)|!\[|https?://|\{\{|<[^>]+>", re.M)


def write_json(path: Path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def fetch(url: str):
    request = urllib.request.Request(url, headers={"User-Agent": "PetLMResearch/1.0 (CC BY 4.0 corpus acquisition)"})
    with urllib.request.urlopen(request, timeout=40) as response:
        data = response.read()
        receipt = {"url": url, "final_url": response.geturl(), "http_status": response.status,
                   "retrieved_at_utc": datetime.now(timezone.utc).isoformat(), "bytes": len(data),
                   "sha256": hashlib.sha256(data).hexdigest()}
    if receipt["http_status"] != 200:
        raise ValueError(f"Unexpected HTTP status {receipt['http_status']} for {url}")
    return data, receipt


def split_markdown(text: str):
    blocks = []
    current = []
    fenced = False
    for line in text.splitlines():
        if re.match(r"^\s*(```|~~~)", line):
            if current:
                blocks.append("\n".join(current))
                current = []
            fenced = not fenced
            blocks.append("")
            continue
        if fenced:
            continue
        if not line.strip() or line.startswith("#"):
            if current:
                blocks.append("\n".join(current))
                current = []
            blocks.append("")
        else:
            current.append(line)
    if current:
        blocks.append("\n".join(current))
    for block in blocks:
        if MARKDOWN_UNSAFE.search(block):
            continue
        value = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", block)
        value = re.sub(r"[*_]{1,3}", "", value)
        value = normalize(re.sub(r"\s+", " ", value))
        if value:
            yield value


def split_tex(text: str):
    # Strip a small, explicit set of prose formatting/citation macros; math and
    # list environments remain excluded instead of being heuristically rewritten.
    text = re.sub(r"(?m)^\s*%.*$", "", text)
    for block in re.split(r"\n\s*\n+", text):
        value = block.strip()
        if not value or re.search(r"\\begin\{(?:itemize|enumerate|description|align|gather|equation|array|tabular)", value):
            continue
        value = re.sub(r"\\cite(?:\[[^\]]*\])?\{[^{}]*\}|\\index(?:\[[^\]]*\])?\{[^{}]*\}", "", value)
        value = re.sub(r"\\(?:label|ref|eqref|pageref)\{[^{}]*\}", "", value)
        value = re.sub(r"\\(?:emph|textbf|textit|underline|textrm|textsf|texttt|mbox)\{([^{}]*)\}", r"\1", value)
        value = re.sub(r"\$[^$\n]*\$", "", value)
        value = re.sub(r"\\%", "%", value).replace("``", "“").replace("''", "”")
        value = re.sub(r"\\(?:chapter|section|subsection|subsubsection|paragraph)\*?\{[^{}]*\}", "", value)
        value = re.sub(r"\\(?:smallskip|medskip|bigskip|noindent|par|item)\b", "", value)
        value = re.sub(r"\\[A-Za-z@]+\*?(?:\[[^\]]*\])?", "", value)
        value = value.replace("\\", " ")
        if LATEX_UNSAFE.search(value) or re.search(r"[\[\]<>]|https?://|www\.", value):
            continue
        value = normalize(re.sub(r"\s+", " ", value))
        if value:
            yield value


def quality_reason(text: str):
    if not MIN_CHARS <= len(text) <= MAX_CHARS:
        return "length"
    if LATEX_UNSAFE.search(text) or MARKDOWN_UNSAFE.search(text) or "\ufffd" in text:
        return "markup_or_replacement"
    if any(pattern.search(text) for pattern in (PHONE, EMAIL, CN_ID, CARD, PRIVATE_DETAIL)):
        return "personal_or_contact_pattern"
    normalized = compact(text)
    if len(re.findall(r"[\u3400-\u9fff]", normalized)) / max(1, len(normalized)) < 0.65:
        return "low_chinese_ratio"
    if len(re.findall(r"[。！？!?\.]", text)) < 2 or not END.search(text):
        return "incomplete_sentences"
    if re.search(r"(?:的的|了了|。。|，，|,,|\.\.)", text):
        return "obvious_text_defect"
    if re.search(r"(如下|以下代码|上图|下图|见图|上述|本节|上一节|下一节|本文证明|证明如下)", text[:100]):
        return "context_dependent"
    return None


def main():
    project = Path(sys.argv[1]).resolve()
    output = project / "data/petlm/experiments/foundation-chinese-quality-cycle-r1/github-ccby-pilot-r1"
    partition_path = output / "source-partition-r1.json"
    evidence_path = output / "license-evidence-manifest-r1.json"
    partition = json.loads(partition_path.read_text(encoding="utf-8"))
    evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    if partition["status"] != "roles_fixed_before_text_sampling" or evidence["status"] != "all_selected_repository_license_files_verified_cc_by_4_0":
        raise ValueError("Source roles or license evidence are not fixed and verified")
    selection_path = output / "source-selection-r1.json"
    if selection_path.exists():
        selection = json.loads(selection_path.read_text(encoding="utf-8"))
        expected = {(source["repo"], source["commit"], path, source["role"])
                    for source in partition["sources"] for path in SELECTION[source["repo"]]}
        actual = {(doc["repo"], doc["commit"], doc["path"], doc["role"]) for doc in selection["documents"]}
        if selection["source_partition_sha256"] != checksum(partition_path) or actual != expected:
            raise ValueError("Existing fixed document selection differs; refusing to replace it")
    else:
        # Persist exact file selection before downloading any body text.
        selection = {"kind": "fixed_document_selection_v1", "fixed_at_utc": datetime.now(timezone.utc).isoformat(),
                     "source_partition_sha256": checksum(partition_path), "documents": []}
        for source in partition["sources"]:
            repo = source["repo"]
            tree_bytes, tree_receipt = fetch(f"https://api.github.com/repos/{repo}/git/trees/{source['commit']}?recursive=1")
            tree = json.loads(tree_bytes)
            if tree.get("truncated"):
                raise ValueError(f"Incomplete Git tree for {repo}")
            by_path = {item["path"]: item for item in tree["tree"] if item.get("type") == "blob"}
            for path in SELECTION[repo]:
                blob = by_path.get(path)
                if not blob:
                    raise ValueError(f"Selected document absent at pinned commit: {repo}/{path}")
                selection["documents"].append({"repo": repo, "commit": source["commit"], "path": path,
                    "blob_sha": blob["sha"], "role": source["role"], "source_group": repo,
                    "split_group": f"{repo}:{path}", "license": "CC-BY-4.0", "tree_receipt": tree_receipt})
        write_json(selection_path, selection)

    raw_dir = output / "raw"
    raw_dir.mkdir(exist_ok=True)
    downloaded = []
    for doc in selection["documents"]:
        url = f"https://raw.githubusercontent.com/{doc['repo']}/{doc['commit']}/{doc['path']}"
        doc_dir = raw_dir / doc["repo"].replace("/", "__")
        path = doc_dir / doc["path"]
        receipt_path = path.with_suffix(path.suffix + ".receipt.json")
        if path.is_file() and receipt_path.is_file():
            data = path.read_bytes()
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
            if receipt.get("url") != url or receipt.get("sha256") != hashlib.sha256(data).hexdigest():
                raise ValueError(f"Existing document receipt mismatch: {path}")
        else:
            data, receipt = fetch(url)
        # GitHub's tree object hash is checked against the exact byte payload.
        git_blob = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
        if git_blob != doc["blob_sha"]:
            raise ValueError(f"Pinned blob mismatch: {doc['repo']}/{doc['path']}")
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.is_file():
            path.write_bytes(data)
        if not receipt_path.is_file():
            write_json(receipt_path, receipt)
        downloaded.append({**doc, "raw_path": str(path.relative_to(output)), "raw_sha256": receipt["sha256"],
                           "retrieved_at_utc": receipt["retrieved_at_utc"]})

    base = project / "data/petlm/prepared-chinese-v26r1-strict"
    token_dir = project / "data/petlm/tokens-chinese-v26r1-strict-24k"
    parent_manifest = json.loads((base / "manifest.json").read_text(encoding="utf-8"))
    parent_index = json.loads((base / "clean-index.meta.json").read_text(encoding="utf-8"))
    if checksum(base / "manifest.json") != parent_index["snapshot_manifest_sha256"] or checksum(base / "clean-index.sqlite") != parent_index["index_sha256"]:
        raise ValueError("Parent clean index integrity check failed")
    tokenizer_meta = json.loads((token_dir / "manifest.json").read_text(encoding="utf-8"))
    if checksum(token_dir / "tokenizer.model") != tokenizer_meta["tokenizer_sha256"]:
        raise ValueError("Tokenizer integrity check failed")
    tokenizer = spm.SentencePieceProcessor(model_proto=(token_dir / "tokenizer.model").read_bytes())
    db = sqlite3.connect((base / "clean-index.sqlite").resolve().as_uri() + "?mode=ro", uri=True)
    candidates, rejected = [], Counter()
    try:
        for doc in downloaded:
            path = output / doc["raw_path"]
            content = path.read_text(encoding="utf-8")
            source = next(item for item in partition["sources"] if item["repo"] == doc["repo"])
            blocks = split_tex(content) if path.suffix == ".tex" else split_markdown(content)
            for index, text in enumerate(blocks):
                reason = quality_reason(text)
                if reason:
                    rejected[f"{doc['repo']}/{reason}"] += 1
                    continue
                full, prefix = canonical_hashes(text)
                if db.execute("SELECT 1 FROM hashes WHERE full=? OR prefix=? LIMIT 1", (full, prefix)).fetchone():
                    rejected[f"{doc['repo']}/parent_full_prefix_overlap"] += 1
                    continue
                ids = tokenizer.encode(text)
                if tokenizer.unk_id() in ids or compact(tokenizer.decode(ids)) != compact(text):
                    rejected[f"{doc['repo']}/tokenizer_roundtrip"] += 1
                    continue
                candidates.append({"id": full, "source": doc["repo"], "source_group": doc["source_group"],
                    "text": text, "split": "train" if doc["role"] == "train_only" else "validation",
                    "split_group": doc["split_group"], "source_path": doc["path"],
                    "origin": f"https://github.com/{doc['repo']}/blob/{doc['commit']}/{doc['path']}",
                    "history_url": f"https://github.com/{doc['repo']}/commits/{doc['commit']}/{doc['path']}",
                    "attribution": source["attribution"], "license": "CC-BY-4.0",
                    "license_url": "https://creativecommons.org/licenses/by/4.0/",
                    "commit": doc["commit"], "git_blob_sha": doc["blob_sha"],
                    "raw_document_sha256": doc["raw_sha256"], "block_index": index,
                    "tokens_with_eos": len(ids) + 1, "human_review_status": "pending",
                    "human_decision": None, "training_eligible": False})
    finally:
        db.close()

    # Deduplicate within this pilot by full, prefix, paragraph, and long-sentence fingerprints.
    unique, seen = [], set()
    for row in sorted(candidates, key=lambda item: (item["split"], item["source"], item["source_path"], item["id"])):
        fp = fingerprints(row["text"])
        if seen & fp:
            rejected[f"{row['source']}/candidate_fingerprint_duplicate"] += 1
            continue
        seen.update(fp)
        unique.append(row)

    sampled = []
    for repo in SELECTION:
        pool = sorted((row for row in unique if row["source"] == repo),
                      key=lambda item: (item["source_path"], item["id"]))
        by_document = {}
        for row in pool:
            by_document.setdefault(row["source_path"], []).append(row)
        selected_count = 0
        for round_index in range(max((len(rows) for rows in by_document.values()), default=0)):
            for rows in by_document.values():
                if round_index < len(rows) and selected_count < MAX_PER_SOURCE:
                    sampled.append(rows[round_index])
                    selected_count += 1
    if not any(row["split"] == "train" for row in sampled):
        raise ValueError("No train prose passed strict screening")
    if len({row["source"] for row in sampled if row["split"] == "validation"}) < 2:
        raise ValueError("Fewer than two independent validation sources passed strict screening")

    review_path = output / "review.json"
    write_json(review_path, {"status": "pending_human_review", "scope": "All sampled rows; no unsampled rows are admitted.",
        "rows": sampled, "prior_review_overlap_check": "New pinned repositories; parent exact/prefix index checked."})
    lines = ["# 新发布者 CC BY 4.0 中文材料审核批次 r1", "",
        "来源角色在正文采样前固定：wenweili/AlJabr-1 仅作训练；xagr/GRAVITY 与 bfenetworks/bfe-book 仅作独立验证。",
        "三个仓库均在固定提交中核验了 CC BY 4.0 许可证文件。保留提交、文件哈希、作者历史与署名。",
        "已对父模型训练/验证/测试切分做精确及前缀重叠筛查；本批为小样候选，不是冻结盲测集。",
        "逐条审核自然度、语法、语义完整、事实范围、隐私、正文是否含第三方材料以及署名/许可。全部条目当前待审核。", ""]
    for i, row in enumerate(sampled, 1):
        lines.extend([f"## CCBY-{i:03d} · {row['source']} · {row['split']}",
            f"文件：{row['source_path']}", f"来源：{row['origin']}", f"作者历史：{row['history_url']}",
            f"署名：{row['attribution']}", f"许可：{row['license']} · {row['license_url']}", "",
            row["text"], "", "人工结论：待审核", "审核人：", "理由：", ""])
    (output / "review.md").write_text("\n".join(lines), encoding="utf-8")

    counts, tokens = Counter(), Counter()
    for row in sampled:
        counts[f"{row['source']}/{row['split']}"] += 1
        tokens[f"{row['source']}/{row['split']}"] += row["tokens_with_eos"]
    manifest = {
        "kind": "github_ccby_chinese_pilot_r1", "status": "pending_human_review",
        "source_partition_sha256": checksum(partition_path), "source_selection_sha256": checksum(selection_path),
        "license_evidence_sha256": checksum(evidence_path), "parent_manifest_sha256": checksum(base / "manifest.json"),
        "tokenizer_sha256": tokenizer_meta["tokenizer_sha256"], "source_roles": partition,
        "downloaded_documents": downloaded, "counts": dict(counts), "tokens_with_eos": dict(tokens),
        "review_rows": len(sampled), "candidate_rows_before_bound": len(unique),
        "rejected": dict(rejected), "human_review_completed": False, "training_ready": False,
        "training_started": False, "sft_allowed": False, "physical_actuation": "disabled",
        "limitations": ["Technical textbook prose is not everyday conversation.",
            "License verification does not establish text quality or correctness.",
            "Sample approval does not admit unreviewed candidates.",
            "This is source-independent validation material, not a frozen blind acceptance set."],
    }
    write_json(output / "manifest.json", manifest)
    print(json.dumps({"status": manifest["status"], "review_rows": len(sampled), "counts": dict(counts),
        "tokens_with_eos": dict(tokens), "candidate_rows_before_bound": len(unique),
        "rejected": dict(rejected), "training_started": False}, ensure_ascii=False))


if __name__ == "__main__":
    main()
