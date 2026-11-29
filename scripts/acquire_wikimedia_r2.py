"""Acquire and screen a source-disjoint Wikimedia Chinese pilot; never train."""
import bz2
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil
import unicodedata
from urllib.parse import quote, urlsplit
import urllib.request
import xml.etree.ElementTree as ET

import sentencepiece as spm

from petlm.foundation_diagnostics import compact
from petlm.pretrain_corpus import to_simplified, prohibited_character_ratio, repeated_shingle_ratio
from petlm.pretrain_increment import PHONE, EMAIL, CN_ID, CARD, PRIVATE_DETAIL
from petlm.run import checksum


DATE = "20261101"
LICENSE = "CC-BY-SA-4.0"
LICENSE_URL = "https://creativecommons.org/licenses/by-sa/4.0/"
PROJECTS = {
    "zhwikiversity": {"role": "train", "host": "zh.wikiversity.org"},
    "zhwikinews": {"role": "validation", "host": "zh.wikinews.org"},
}
END = re.compile(r"[。！？][”’」』）)\"]*$")
UNSUITABLE_TITLE = re.compile(
    "医|药|病|护理|解剖|临床|健康|性学|性教育|法律|投资|股票|博彩|赌博|军|枪|武器|爆炸|"
    "圣经|佛|易经|周易|论语|孟子|史记|古文|文言|唐诗|宋词|色情|自杀|自伤|毒品|"
    "战争|暴力|犯罪|歧视|政治人物|选举|抗议|示威|地震|灾难|突发"
)
RIGHTS_CONCERN = re.compile(
    r"copyvio|copyright violation|fair[ _-]?use|non[ _-]?free|侵权|侵權|版权所有|版權所有|"
    r"未经.{0,8}许可|未經.{0,8}許可|禁止转载|禁止轉載|保留所有权利|保留所有權利",
    re.I,
)
OUTSIDE_SCOPE = re.compile(
    "治疗|药物|处方|服药|用药|疗效|诊断|癌症|糖尿病|疫苗|感染|疾病|中毒|自杀|自伤|"
    "毒品|色情|性交|性爱|强奸|赌博|博彩|彩票|股票|证券|贷款|借贷|炸药|爆炸物|枪支|"
    "战斗|恐怖袭击|抗议|示威|战争|歧视|偷渡|行贿|贿赂|偷窃|诈骗|盗窃|骗术|逃税|"
    "避税|走私|微信号|加微信|热线|客服电话|预订|预约|特价|促销|包邮|限时优惠"
)
DEPENDENT = re.compile(
    r"^(?:因此|所以|此外|然而|不过|但是|而且|接着|然后|最后|综上|由此|上述|这时|此时|"
    r"这就|同样|相反|例如|比如)|如[上下]图|下图|上图|下表|上表|见图|如图|参见|"
    r"前文|前面提到|后文|见上文|见下文|以下.*[:：]$"
)


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def fetch(url: str, path: Path) -> dict:
    request = urllib.request.Request(url, headers={"User-Agent": "PetLMResearch/1.0 (dataset provenance contact: local research project)"})
    with urllib.request.urlopen(request, timeout=60) as response, path.open("wb") as out:
        status = response.status
        shutil.copyfileobj(response, out)
        final_url = response.geturl()
    expected_host = urlsplit(url).hostname
    if status != 200 or urlsplit(final_url).hostname != expected_host:
        path.unlink(missing_ok=True)
        raise ValueError(f"Unexpected HTTP response or cross-host redirect: {status} {final_url}")
    return {"url": url, "final_url": final_url, "http_status": status,
            "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
            "bytes": path.stat().st_size, "sha256": checksum(path)}


def get_or_fetch(url: str, path: Path) -> dict:
    receipt_path = path.with_name(path.name + ".receipt.json")
    if path.is_file() and receipt_path.is_file():
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        if (receipt.get("url") != url or receipt.get("http_status", 200) != 200
                or urlsplit(receipt.get("final_url", "")).hostname != urlsplit(url).hostname
                or receipt.get("bytes") != path.stat().st_size
                or receipt.get("sha256") != checksum(path)):
            raise ValueError(f"Existing source does not match its receipt: {path}")
        return receipt
    receipt = fetch(url, path)
    write_json(receipt_path, receipt)
    return receipt


def raw_page_rows(path: Path):
    with bz2.open(path) as stream:
        context = ET.iterparse(stream, events=("start", "end"))
        _, root = next(context)
        for event, elem in context:
            if event == "end" and elem.tag.endswith("}page"):
                ns = elem.tag[:-4]
                if elem.findtext(ns + "ns") == "0" and elem.find(ns + "redirect") is None:
                    yield {"title": elem.findtext(ns + "title"), "page_id": elem.findtext(ns + "id"),
                           "revision_id": elem.findtext(ns + "revision/" + ns + "id"),
                           "timestamp": elem.findtext(ns + "revision/" + ns + "timestamp"),
                           "raw": elem.findtext(ns + "revision/" + ns + "text") or ""}
                root.clear()


def normalize(text: str) -> str:
    return to_simplified(unicodedata.normalize("NFKC", text)).strip()


def fingerprints(text: str):
    norm = compact(text)
    pieces = [norm, norm[:300]]
    pieces.extend(compact(p) for p in text.splitlines() if len(compact(p)) >= 80)
    pieces.extend(compact(p) for p in re.split(r"[。！？!?\n]+", text) if len(compact(p)) >= 40)
    return {hashlib.sha256(p.encode()).digest() for p in pieces}


def paragraphs(raw: str):
    section = ""
    for index, block in enumerate(re.split(r"\n\s*\n|(?=^={1,6}[^=])", raw, flags=re.M)):
        block = block.strip()
        if not block:
            continue
        heading = re.match(r"^=+\s*(.*?)\s*=+\s*(?:\n|$)", block)
        if heading:
            section = heading[1].strip()
            block = block[heading.end():].strip()
        if not block:
            continue
        if re.search(r"\{\{|\}\}|\|\{|\|\}|<|>|-\{|\}-|__|https?://|www\.|^\s*[*#;:=|]", block, re.M | re.I):
            yield index, section, None, "non_prose_structure_or_external_link"
            continue
        text = normalize(re.sub(r"\s+", " ", re.sub(r"\[\[([^]|]+\|)?([^]]+)\]\]", r"\2", block)))
        text = re.sub(r"'{2,5}", "", text)
        yield index, section, text, None


def quality_reason(text: str):
    if not 200 <= len(text) <= 4000:
        return "paragraph_length"
    if OUTSIDE_SCOPE.search(text):
        return "outside_scope_or_sensitive_topic"
    if any(pattern.search(text) for pattern in (PHONE, EMAIL, CN_ID, CARD, PRIVATE_DETAIL)):
        return "personal_or_contact_pattern"
    if prohibited_character_ratio(text) or re.search(r"[\[\]{}<>|=\\]|\ufffd|的的|了了|。。", text):
        return "residual_markup_or_defect"
    norm = compact(text)
    if len(re.findall(r"[\u3400-\u9fff]", norm)) / max(1, len(norm)) < .78:
        return "low_chinese_ratio"
    if len(re.findall(r"[A-Za-z]", norm)) / max(1, len(norm)) > .025:
        return "latin_heavy"
    if len(re.findall(r"\d", norm)) / max(1, len(norm)) > .035:
        return "digit_heavy"
    if not END.search(text) or len(re.findall("[。！？]", text)) < 3:
        return "insufficient_complete_sentences"
    if DEPENDENT.search(text):
        return "context_dependent"
    if len(re.findall("的|了|是|在|可以|如果|因为|这个|一个", text)) / max(1, len(text)) < .025:
        return "insufficient_modern_prose_signals"
    if repeated_shingle_ratio(text) > .08:
        return "repetition"
    return None


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root, raw, output = args.project_root.resolve(), args.raw.resolve(), args.output.resolve()
    if output.exists():
        raise FileExistsError(output)
    raw.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=False)

    source_receipts = {}
    for filename, url in [
        ("dumps-legal.html", "https://dumps.wikimedia.org/legal.html"),
        ("cc-by-sa-4.0.html", "https://creativecommons.org/licenses/by-sa/4.0/"),
        *[(f"{project}-{DATE}-index.html", f"https://dumps.wikimedia.org/{project}/{DATE}/") for project in PROJECTS],
        *[(f"{project}-{DATE}-sha1sums.txt", f"https://dumps.wikimedia.org/{project}/{DATE}/{project}-{DATE}-sha1sums.txt") for project in PROJECTS],
    ]:
        path = raw / filename
        receipt = get_or_fetch(url, path)
        source_receipts[filename] = receipt
    if LICENSE_URL not in (raw / "dumps-legal.html").read_text(encoding="utf-8", errors="replace"):
        raise ValueError("Official Wikimedia dump legal page does not contain expected CC BY-SA terms")

    parent = root / "data/petlm/prepared-chinese-v26r1-strict"
    parent_manifest = json.loads((parent / "manifest.json").read_text(encoding="utf-8"))
    parent_index_meta = json.loads((parent / "clean-index.meta.json").read_text(encoding="utf-8"))
    if parent_index_meta["snapshot_manifest_sha256"] != checksum(parent / "manifest.json") or parent_index_meta["index_sha256"] != checksum(parent / "clean-index.sqlite"):
        raise ValueError("Parent dedup index verification failed")
    tokenizer_dir = root / "data/petlm/tokens-chinese-v26r1-strict-24k"
    tokenizer_manifest = json.loads((tokenizer_dir / "manifest.json").read_text(encoding="utf-8"))
    if checksum(tokenizer_dir / "tokenizer.model") != tokenizer_manifest["tokenizer_sha256"]:
        raise ValueError("Tokenizer checksum verification failed")
    tokenizer = spm.SentencePieceProcessor(model_proto=(tokenizer_dir / "tokenizer.model").read_bytes())
    import sqlite3
    db = sqlite3.connect((parent / "clean-index.sqlite").as_uri() + "?mode=ro", uri=True)

    rows, pages, rejected, source_hashes = [], Counter(), Counter(), {}
    try:
        for project, meta in PROJECTS.items():
            archive_name = f"{project}-{DATE}-pages-articles.xml.bz2"
            archive = raw / archive_name
            source_hashes[archive_name] = get_or_fetch(f"https://dumps.wikimedia.org/{project}/{DATE}/{archive_name}", archive)
            sums = (raw / f"{project}-{DATE}-sha1sums.txt").read_text(encoding="utf-8")
            expected = next(line.split()[0] for line in sums.splitlines() if line.split()[-1] == archive_name)
            with archive.open("rb") as stream:
                actual = hashlib.file_digest(stream, "sha1").hexdigest()
            if actual != expected:
                raise ValueError(f"Official SHA1 mismatch: {archive_name}")
            source_hashes[archive_name]["official_sha1"] = expected
            host = meta["host"]
            for page in raw_page_rows(archive):
                pages[project] += 1
                title = normalize(page["title"] or "")
                if (meta["role"] == "train" and UNSUITABLE_TITLE.search(title)) or RIGHTS_CONCERN.search(page["raw"]):
                    rejected[f"{project}/page_scope_or_rights_concern"] += 1
                    continue
                split_group = hashlib.sha256((project + ":" + normalize(title.split("/")[0])).encode()).hexdigest()
                for index, section, text, why in paragraphs(page["raw"]):
                    why = why or quality_reason(text)
                    if why:
                        rejected[f"{project}/{why}"] += 1
                        continue
                    full, prefix = __import__("petlm.pretrain_increment", fromlist=["canonical_hashes"]).canonical_hashes(text)
                    if db.execute("SELECT 1 FROM hashes WHERE full=? OR prefix=? LIMIT 1", (full, prefix)).fetchone():
                        rejected[f"{project}/parent_exact_prefix_duplicate"] += 1
                        continue
                    ids = tokenizer.encode(text)
                    if tokenizer.unk_id() in ids or compact(tokenizer.decode(ids)) != compact(text):
                        rejected[f"{project}/tokenizer_roundtrip"] += 1
                        continue
                    role = meta["role"]
                    split = "train" if role == "train" else "validation"
                    row = {
                        "id": full, "source": project, "text": text, "title": title,
                        "original_title": page["title"], "section": normalize(section), "split": split,
                        "split_group": split_group, "origin": f"https://{host}/w/index.php?title={quote(page['title'])}&oldid={page['revision_id']}",
                        "history_url": f"https://{host}/w/index.php?title={quote(page['title'])}&action=history",
                        "license": LICENSE, "license_url": LICENSE_URL,
                        "attribution": f"{page['title']} — {host} contributors; see revision and history URLs.",
                        "revision_id": page["revision_id"], "revision_timestamp": page["timestamp"],
                        "page_id": page["page_id"], "paragraph_index": index,
                        "raw_page_text_sha256": hashlib.sha256(page["raw"].encode()).hexdigest(),
                        "tokens_with_eos": len(ids) + 1, "human_review_status": "pending",
                        "human_decision": None, "training_eligible": False,
                    }
                    rows.append(row)
            print(f"{project}: pages={pages[project]}, provisional_rows={len(rows)}", flush=True)

        # Reject exact, prefix, paragraph, and long-sentence overlap with every parent split.
        wanted = set().union(*(fingerprints(row["text"]) for row in rows)) if rows else set()
        parent_overlap = set()
        for split in ("train", "validation", "test"):
            path = parent / f"{split}.jsonl"
            if checksum(path) != parent_manifest["files"][path.name]:
                raise ValueError(f"Parent split changed during overlap check: {split}")
            with path.open(encoding="utf-8") as stream:
                for line in stream:
                    parent_overlap.update(fingerprints(json.loads(line)["text"]) & wanted)
            print(f"parent {split}: fingerprint scan complete", flush=True)

        # Candidate-level dedup preserves the independent news source for validation.
        kept, seen = [], set()
        for row in sorted(rows, key=lambda item: (item["split"] != "validation", item["id"])):
            hashes = fingerprints(row["text"])
            if hashes & parent_overlap:
                rejected[f"{row['source']}/parent_fingerprint_overlap"] += 1
                continue
            if hashes & seen:
                rejected[f"{row['source']}/candidate_prefix_paragraph_sentence_duplicate"] += 1
                continue
            seen.update(hashes)
            kept.append(row)
    finally:
        db.close()

    counters, token_counts = Counter(), Counter()
    for split in ("train", "validation"):
        with (output / f"{split}-candidates.jsonl").open("x", encoding="utf-8", newline="\n") as stream:
            for row in kept:
                if row["split"] == split:
                    counters[f"{row['source']}/{split}"] += 1
                    token_counts[f"{row['source']}/{split}"] += row["tokens_with_eos"]
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")

    # Select a small stratified, reviewable sample; all candidates remain ineligible pending review.
    samples = []
    for project, meta in PROJECTS.items():
        target_split = meta["role"]
        pool = [row for row in kept if row["source"] == project and row["split"] == target_split]
        by_group = {}
        for row in sorted(pool, key=lambda item: item["id"]):
            by_group.setdefault(row["split_group"], row)
        samples.extend(list(by_group.values())[: (40 if target_split == "train" else 30)])
    review = {"status": "pending_human_review", "scope": "Stratified sample only; all validation source is distinct from training source; sample approval is not corpus admission.", "rows": samples}
    write_json(output / "review.json", review)
    lines = [
        "# 新来源中文正文与独立验证：人工抽样复核", "",
        "来源：中文维基学院（仅训练候选）与中文维基新闻（仅验证候选），官方 2026-11-01 转储；CC BY-SA 4.0。",
        "保留独立原段落、版本号、页面历史和归属信息；仅去除常规 wiki 标记、统一空白/Unicode 并转为简体中文，不拼接或改写。",
        "自动检查不等同人工质量审核；请检查语言自然度、上下文完整、事实可靠、隐私、敏感内容和页面级版权例外。",
        "新闻来源整库隔离在 validation，不进入训练；本批不是冻结盲测集。", "",
    ]
    for index, row in enumerate(samples, 1):
        lines += [f"## R2-{index:03d} · {row['source']} · {row['split']}",
                  f"标题：{row['title']} / {row['section']}", f"页面：{row['origin']}",
                  f"作者历史：{row['history_url']}", f"修订号：{row['revision_id']}（{row['revision_timestamp']}）",
                  f"许可：{row['license']} · {row['license_url']}", "", row["text"], "",
                  "人工结论：待审核", "审核人：", "理由：", ""]
    (output / "review.md").write_text("\n".join(lines), encoding="utf-8")
    (output / "ATTRIBUTION.md").write_text(
        "# Attribution and modifications\n\n"
        "Sources: Wikimedia contributors, Chinese Wikiversity and Chinese Wikinews, official 2026-11-01 dumps.\n"
        "Text license: CC BY-SA 4.0. Each record contains a permanent revision URL and page history URL.\n"
        "Modifications: isolated original paragraphs; removed wiki markup; normalized whitespace and Unicode; converted Traditional Chinese to Simplified Chinese.\n"
        "Preserve attribution, license, modification notice, and ShareAlike terms when redistributing adapted text. Page-specific exceptions override general licensing.\n",
        encoding="utf-8",
    )
    manifest = {
        "kind": "wikimedia_source_disjoint_pilot_r2", "status": "pending_human_review_not_training_eligible",
        "recorded_date": datetime.now(timezone.utc).date().isoformat(), "license": LICENSE,
        "source_receipts": source_receipts, "archive_receipts": source_hashes,
        "parent_manifest_sha256": checksum(parent / "manifest.json"),
        "parent_clean_index_sha256": checksum(parent / "clean-index.sqlite"),
        "tokenizer_sha256": tokenizer_manifest["tokenizer_sha256"],
        "roles": {project: meta["role"] for project, meta in PROJECTS.items()},
        "pages": dict(pages), "counts": dict(counters), "tokens_with_eos": dict(token_counts),
        "review_rows": len(samples), "rejected": dict(rejected),
        "split_policy": "source-disjoint: zh wikiversity train only; zh wikinews validation only; no test claimed",
        "overlap_policy": "checked against verified v26r1 clean index and full/prefix/paragraph/long-sentence fingerprints across all parent train/validation/test splits; candidate-level same fingerprints deduplicated",
        "limitations": ["Automated overlap screening does not prove non-overlap against every historical external corpus.",
                        "Human sample approval does not approve unreviewed candidates or satisfy the 2B-token corpus gate.",
                        "Wikinews validation is source-independent from Wikiversity training but is not a formal blind acceptance set."],
        "training_started": False, "training_ready": False, "sft_allowed": False,
        "files": {path.name: checksum(path) for path in output.iterdir() if path.is_file()},
    }
    write_json(output / "manifest.json", manifest)
    print(json.dumps({"pages": dict(pages), "counts": dict(counters), "tokens": dict(token_counts),
                      "review_rows": len(samples), "rejected": dict(rejected)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
