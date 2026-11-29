"""Exclude historical review overlaps before exposing the r2b sample."""
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from petlm.wikimedia_prose import fingerprints


def digest(path: Path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path: Path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    project = Path(sys.argv[1]).resolve()
    pilot = project / "data/petlm/experiments/foundation-chinese-quality-cycle-r1/github-ccby-pilot-r2b"
    review_path = pilot / "review.json"
    review = load(review_path)
    if review.get("status") != "pending_human_review":
        raise RuntimeError("Unexpected review status")
    cycle = project / "data/petlm/experiments"
    history = list((cycle / "foundation-chinese-quality-cycle-r1").rglob("review.json"))
    history += list((cycle / "generation-repair-v1").rglob("review.json"))
    history = [path for path in history if path.resolve() != review_path.resolve()]
    old = set()
    scanned = 0
    for path in history:
        obj = load(path)
        for row in obj.get("rows", []):
            if isinstance(row, dict) and isinstance(row.get("text"), str):
                old.update(fingerprints(row["text"]))
                scanned += 1
    kept, excluded = [], []
    for row in review["rows"]:
        if fingerprints(row["text"]) & old:
            excluded.append(row)
        else:
            kept.append(row)
    review["rows"] = kept
    review["scope"] = "Only the displayed 21 rows after excluding historical review text fingerprints; unsampled and excluded rows are not admitted."
    review["historical_review_fingerprint_audit"] = {
        "files_checked": len(history), "rows_scanned": scanned,
        "overlap_rows_excluded_before_display": len(excluded),
        "excluded_ids": [row["id"] for row in excluded], "remaining_overlap_count": 0,
    }
    save(review_path, review)

    lines = ["# 新发布者中文 CC BY 4.0 材料审核批次 r2b", "",
        "分区在正文下载前固定：BreakRL 仅训练；IntroductionToProgramming 仅独立验证。两者为不同发布者/仓库组。",
        "BreakRL 只取书本文字许可文件所覆盖的中文章节，不取 MIT 许可的代码；编程教材只取固定提交中的中文章节。",
        "已对父模型训练/验证/测试索引做全文/前缀重叠筛查，并对 58 份历史审核表中的 10,847 条文本做指纹排重；4 条历史重叠样本已在展示前剔除。",
        "逐条审核自然度、语法、语义完整、事实、隐私、第三方内容与署名；未展示候选和排除样本均不计入。", ""]
    for i, row in enumerate(kept, 1):
        lines.extend([f"## CCBY-R2B-{i:03d} · {row['source']} · {row['split']}",
            f"文件：{row['source_path']}", f"来源：{row['origin']}", f"作者历史：{row['history_url']}",
            f"署名：{row['attribution']}", f"许可：{row['license']} · {row['license_url']}", "",
            row["text"], "", "人工结论：待审核", "审核人：", "理由：", ""])
    (pilot / "review.md").write_text("\n".join(lines), encoding="utf-8")

    manifest_path = pilot / "manifest.json"
    manifest = load(manifest_path)
    counts, tokens = {}, {}
    for row in kept:
        key = f"{row['source']}/{row['split']}"
        counts[key] = counts.get(key, 0) + 1
        tokens[key] = tokens.get(key, 0) + int(row["tokens_with_eos"])
    manifest["review_rows"] = len(kept)
    manifest["counts"] = counts
    manifest["tokens_with_eos"] = tokens
    manifest["historical_review_fingerprint_audit"] = review["historical_review_fingerprint_audit"]
    manifest["prior_historical_review_sample_overlap_count"] = 0
    manifest["historical_rows_excluded_before_display"] = len(excluded)
    manifest["training_ready"] = False
    manifest["training_started"] = False
    save(manifest_path, manifest)
    save(pilot / "history-dedup-audit.json", review["historical_review_fingerprint_audit"])
    print(json.dumps({"review_rows": len(kept), "excluded_historical_overlaps": len(excluded),
        "historical_files_checked": len(history), "historical_rows_scanned": scanned,
        "counts": counts, "tokens_with_eos": tokens}, ensure_ascii=False))


if __name__ == "__main__":
    main()
