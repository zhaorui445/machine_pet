import hashlib
import json
from pathlib import Path
import re
import sys


def compact(text: str) -> str:
    return "".join(text.split())


def fingerprints(text: str):
    normalized = compact(text)
    pieces = [normalized, normalized[:300]]
    pieces.extend(compact(part) for part in text.splitlines() if len(compact(part)) >= 80)
    pieces.extend(compact(part) for part in re.split(r"[。！？!?\n]+", text) if len(compact(part)) >= 40)
    return {hashlib.sha256(piece.encode("utf-8")).hexdigest() for piece in pieces}


def read_rows(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def write_json(path: Path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    project = Path(sys.argv[1]).resolve()
    cycle = project / "data/petlm/experiments/foundation-chinese-quality-cycle-r1"
    source = cycle / "wikimedia-pilot-r2d"
    previous_review_files = [
        cycle / "wikimedia-pilot-r1/review.json",
        cycle / "licensed-prose-pilot-r1/review.json",
        cycle / "wikimedia-pilot-r2c/review.json",
        cycle / "wikimedia-pilot-r2d/review.json",
        cycle / "wikimedia-pilot-r2e/review.json",
    ]
    output = cycle / "wikimedia-pilot-r2f"
    if output.exists():
        raise FileExistsError(output)

    source_manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    for name, expected in source_manifest["files"].items():
        path = source / name
        if path.is_file() and digest(path) != expected:
            raise ValueError(f"Source snapshot integrity mismatch: {path}")

    previous_rows = []
    for path in previous_review_files:
        if path.is_file():
            previous_rows.extend(json.loads(path.read_text(encoding="utf-8"))["rows"])
    prior_ids = {row["id"] for row in previous_rows}
    prior_fingerprints = set().union(*(fingerprints(row["text"]) for row in previous_rows))

    pools = {"train": [], "validation": []}
    excluded = {"previously_reviewed_id": 0, "previously_reviewed_text_fingerprint": 0}
    for split in pools:
        for row in read_rows(source / f"{split}-candidates.jsonl"):
            if row["id"] in prior_ids:
                excluded["previously_reviewed_id"] += 1
                continue
            if fingerprints(row["text"]) & prior_fingerprints:
                excluded["previously_reviewed_text_fingerprint"] += 1
                continue
            row.update(human_review_status="pending", human_decision=None, reviewer=None,
                       review_notes="", training_eligible=False)
            pools[split].append(row)

    samples = []
    for split, target in (("train", 40), ("validation", 30)):
        used_groups = set()
        rows = sorted(pools[split], key=lambda row: row["id"])
        selected = []
        for row in rows:
            group = row["split_group"]
            if group in used_groups:
                continue
            used_groups.add(group)
            selected.append(row)
            if len(selected) == target:
                break
        if len(selected) < target:
            raise ValueError(f"Only {len(selected)} fresh {split} groups available; expected {target}")
        samples.extend(selected)

    output.mkdir(parents=False)
    counts, tokens = {}, {}
    for split, rows in pools.items():
        path = output / f"{split}-candidates.jsonl"
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
        counts[split] = len(rows)
        tokens[split] = sum(int(row["tokens_with_eos"]) for row in rows)

    write_json(output / "review.json", {
        "status": "pending_human_review",
        "scope": "70 fresh stratified samples only; all prior displayed samples excluded by ID and full/prefix/paragraph/long-sentence fingerprints. Unreviewed pool is not admitted.",
        "previous_review_files_checked": [str(path.relative_to(project)) for path in previous_review_files],
        "rows": samples,
    })
    lines = [
        "# 新来源隔离中文审核样本 r2f", "",
        "本批只展示此前未展示的 70 条样本，并与 r1、r2c、r2d、r2e 审核文本按 ID、全文、前缀、段落及长句指纹排重。",
        "训练候选仅来自中文维基学院；独立验证候选仅来自中文维基新闻。许可为 CC BY-SA 4.0，须保留页面修订号、作者历史和署名。",
        "本批扩展的是验证样本数量，不增加验证来源种类；不是冻结盲测集。抽样审核通过不代表剩余未抽样候选通过。", "",
        "逐条检查自然度、完整性、事实范围、隐私、页面级版权例外和许可署名；写明通过/拒绝/待定与理由。", "",
    ]
    for index, row in enumerate(samples, 1):
        lines.extend([
            f"## R2F-{index:03d} · {row['source']} · {row['split']}",
            f"标题：{row['title']} / {row['section']}",
            f"页面：{row['origin']}", f"作者历史：{row['history_url']}",
            f"修订号：{row['revision_id']}（{row['revision_timestamp']}）",
            f"许可：{row['license']} · {row['license_url']}", "", row["text"], "",
            "人工结论：待审核", "审核人：", "理由：", "",
        ])
    (output / "review.md").write_text("\n".join(lines), encoding="utf-8")
    (output / "ATTRIBUTION.md").write_text((source / "ATTRIBUTION.md").read_text(encoding="utf-8"), encoding="utf-8")

    sample_fps = set().union(*(fingerprints(row["text"]) for row in samples))
    if any(fingerprints(row["text"]) & sample_fps for row in previous_rows):
        raise RuntimeError("Fresh sample overlaps a previously reviewed sample")
    manifest = dict(source_manifest)
    manifest.update({
        "kind": "wikimedia_source_disjoint_pilot_r2f",
        "status": "pending_fresh_human_review_not_training_eligible",
        "supersedes": "wikimedia-pilot-r2e-candidate-pool-only",
        "counts": counts,
        "tokens_with_eos": tokens,
        "review_rows": len(samples),
        "previous_review_rows_checked": len(previous_rows),
        "previous_review_fingerprint_exclusions": excluded,
        "previous_review_sample_overlap_count": 0,
        "sample_decision": None,
        "human_review_completed": False,
        "candidate_pool_admitted": False,
        "training_ready": False,
        "training_started": False,
        "sft_allowed": False,
        "files": {},
    })
    manifest["files"] = {path.name: digest(path) for path in output.iterdir() if path.is_file()}
    write_json(output / "manifest.json", manifest)
    print(json.dumps({"previous_review_rows": len(previous_rows), "excluded": excluded,
                      "fresh_sample_rows": len(samples), "sample_train": sum(r["split"] == "train" for r in samples),
                      "sample_validation": sum(r["split"] == "validation" for r in samples),
                      "fresh_pool": counts, "fresh_pool_tokens": tokens,
                      "sample_fingerprint_overlap": 0, "training_started": False}, ensure_ascii=False))


if __name__ == "__main__":
    main()
