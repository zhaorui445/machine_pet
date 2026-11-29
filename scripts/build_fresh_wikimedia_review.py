import hashlib
import json
from pathlib import Path
import sys


def compact(text: str) -> str:
    return "".join(text.split())


def fingerprints(text: str):
    import re
    normalized = compact(text)
    pieces = [normalized, normalized[:300]]
    pieces.extend(compact(part) for part in text.splitlines() if len(compact(part)) >= 80)
    pieces.extend(compact(part) for part in re.split(r"[。！？!?\n]+", text) if len(compact(part)) >= 40)
    return {hashlib.sha256(piece.encode("utf-8")).hexdigest() for piece in pieces}


def read_rows(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def main() -> None:
    project = Path(sys.argv[1]).resolve()
    cycle = project / "data/petlm/experiments/foundation-chinese-quality-cycle-r1"
    source = cycle / "wikimedia-pilot-r2d"
    output = cycle / "wikimedia-pilot-r2e"
    if output.exists():
        raise FileExistsError(output)

    previous_review_files = [
        cycle / "wikimedia-pilot-r1/review.json",
        cycle / "licensed-prose-pilot-r1/review.json",
        cycle / "wikimedia-pilot-r2c/review.json",
        cycle / "wikimedia-pilot-r2d/review.json",
    ]
    previous_rows = []
    for path in previous_review_files:
        if path.is_file():
            previous_rows.extend(json.loads(path.read_text(encoding="utf-8"))["rows"])
    prior_fingerprints = set()
    prior_ids = set()
    for row in previous_rows:
        prior_ids.add(row["id"])
        prior_fingerprints.update(fingerprints(row["text"]))

    kept_by_split = {"train": [], "validation": []}
    excluded = {"previously_reviewed_id": 0, "previously_reviewed_text_fingerprint": 0}
    candidate_files = {
        "train": source / "train-candidates.jsonl",
        "validation": source / "validation-candidates.jsonl",
    }
    for split, path in candidate_files.items():
        for row in read_rows(path):
            if row["id"] in prior_ids:
                excluded["previously_reviewed_id"] += 1
                continue
            if fingerprints(row["text"]) & prior_fingerprints:
                excluded["previously_reviewed_text_fingerprint"] += 1
                continue
            row["human_review_status"] = "pending"
            row["human_decision"] = None
            row["reviewer"] = None
            row["review_notes"] = ""
            row["training_eligible"] = False
            kept_by_split[split].append(row)

    samples = []
    for split, target in (("train", 40), ("validation", 30)):
        rows = sorted(kept_by_split[split], key=lambda row: row["id"])
        groups = set()
        for row in rows:
            group = row["split_group"]
            if group in groups:
                continue
            groups.add(group)
            samples.append(row)
            if len([item for item in samples if item["split"] == split]) >= target:
                break

    actual_counts = {}
    actual_tokens = {}
    output.mkdir(parents=False)
    for split, rows in kept_by_split.items():
        path = output / f"{split}-candidates.jsonl"
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
        keys = sorted({f"{row['source']}/{split}" for row in rows})
        for key in keys:
            source_name = key.split("/", 1)[0]
            selected = [row for row in rows if row["source"] == source_name]
            actual_counts[key] = len(selected)
            actual_tokens[key] = sum(int(row["tokens_with_eos"]) for row in selected)

    review = {
        "status": "pending_human_review",
        "scope": "70 new stratified samples; prior displayed review text was excluded by ID and exact/prefix/paragraph/long-sentence fingerprints; sample approval is not corpus admission.",
        "previous_review_files_checked": [str(path.relative_to(project)) for path in previous_review_files],
        "rows": samples,
    }
    write_json(output / "review.json", review)
    lines = [
        "# 全新来源隔离中文审核样本 r2e", "",
        "r2e 已排除此前显示在 r1、r2c、r2d 审核表中的 ID、完整文本、前缀、段落及长句指纹。",
        "来源：中文维基学院（训练候选）与中文维基新闻（独立验证候选）；CC BY-SA 4.0。",
        "逐条检查自然度、完整性、事实可靠、隐私和页面级版权例外。样本通过不代表未抽样候选已逐条审核。",
        "新闻全源仅用于 validation，不进入训练；此批不是冻结盲测集。", "",
    ]
    for index, row in enumerate(samples, 1):
        lines += [f"## R2E-{index:03d} · {row['source']} · {row['split']}",
                  f"标题：{row['title']} / {row['section']}", f"页面：{row['origin']}",
                  f"作者历史：{row['history_url']}", f"修订号：{row['revision_id']}（{row['revision_timestamp']}）",
                  f"许可：{row['license']} · {row['license_url']}", "", row["text"], "",
                  "人工结论：待审核", "审核人：", "理由：", ""]
    (output / "review.md").write_text("\n".join(lines), encoding="utf-8")
    (output / "ATTRIBUTION.md").write_text((source / "ATTRIBUTION.md").read_text(encoding="utf-8"), encoding="utf-8")
    shutil_script = source / "screening-source.py"
    if shutil_script.is_file():
        import shutil
        shutil.copy2(shutil_script, output / "screening-source.py")

    prior_overlap = []
    sample_fps = set().union(*(fingerprints(row["text"]) for row in samples)) if samples else set()
    for row in previous_rows:
        if fingerprints(row["text"]) & sample_fps:
            prior_overlap.append(row["id"])
    if prior_overlap:
        raise RuntimeError(f"Fresh sample still overlaps {len(prior_overlap)} previously reviewed rows")

    original_manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    manifest = dict(original_manifest)
    manifest.update({
        "kind": "wikimedia_source_disjoint_pilot_r2e",
        "status": "pending_fresh_human_review_not_training_eligible",
        "supersedes": "wikimedia-pilot-r2d",
        "counts": actual_counts,
        "tokens_with_eos": actual_tokens,
        "review_rows": len(samples),
        "previous_review_rows_checked": len(previous_rows),
        "previous_review_fingerprint_exclusions": excluded,
        "previous_review_sample_overlap_count": 0,
        "human_review_completed": False,
        "candidate_pool_admitted": False,
        "training_ready": False,
        "training_started": False,
        "sft_allowed": False,
        "files": {},
    })
    manifest["files"] = {path.name: digest(path) for path in output.iterdir() if path.is_file()}
    write_json(output / "manifest.json", manifest)
    print(json.dumps({
        "previous_review_rows": len(previous_rows),
        "excluded": excluded,
        "counts": actual_counts,
        "tokens": actual_tokens,
        "review_rows": len(samples),
        "previous_review_sample_overlap_count": 0,
        "training_ready": False,
        "training_started": False,
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
