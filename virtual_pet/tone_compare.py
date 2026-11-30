"""One-off tone A/B: legacy prompt (`tone="legacy"`) versus companion mode.

Run with the local model service on 127.0.0.1:8766:

    .\.venv\Scripts\python.exe -X utf8 virtual_pet\tone_compare.py

It writes data/petlm/tone-ab/results.json (raw) and sheet.md (blind sheet with
randomised A/B labels for human rating). This is a development tool; it is not
used by the app.
"""
import json
import random
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "virtual_pet"), str(ROOT)]

from petlm.behavior_state import BehaviorController  # noqa: E402
from qwen_preview import QwenPreview  # noqa: E402
import mood  # noqa: E402

CASES = [
    "今天上班好累啊",
    "被领导当众批评了，有点难受",
    "不过刚收到消息，下周可以去旅行了！",
    "你猜我今天遇到谁了",
    "我养的多肉好像快死了",
    "下雨了，心情有点闷",
    "今天加班到十点，饭都没吃",
    "我室友总是不洗碗，好烦",
    "我升职了！！！",
    "周末不知道干嘛",
    "我有点想家了",
    "刚跑完五公里，爽",
    "最近老是睡不着",
    "我妈又催我相亲了",
    "今天被夸了，开心",
    "好无聊啊",
    "我好像感冒了",
    "你说我该不该换工作",
    "今天地铁上有人吵架",
    "我做的菜成功了！",
]
OUT = ROOT / "data/petlm/tone-ab"


def build(tone):
    return QwenPreview(review_evidence=True, writing_candidate=True, source_candidate=True,
                       grounded_writing=True, practical_followup=True, care_advice=True,
                       care_revision=True, care_contract=True, causal_sentence=True,
                       current_question=True, monitor_readiness=False, tone=tone)


def answer(preview, text):
    mood.STATE = mood.Mood()
    mood._PATH = None
    preview.response_token_limit = 128
    return preview.reply([], text, BehaviorController(care_revision=True, care_contract=True),
                         (), "小满", "gentle")


def metrics(rows):
    replies = [row["reply"] for row in rows]
    return {
        "food_rate": round(sum(bool(mood.FOOD.search(reply)) for reply in replies) / len(replies), 2),
        "advice_rate": round(sum(bool(mood.ADVICE.search(reply)) for reply in replies) / len(replies), 2),
        "preachy_rate": round(sum(bool(re.search(r"建议你|你应该|调整心态|这种压力", reply)) for reply in replies)
                              / len(replies), 2),
        "question_rate": round(sum("？" in reply or "?" in reply for reply in replies) / len(replies), 2),
        "avg_chars": round(statistics.mean(len(reply) for reply in replies), 1),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    legacy, companion = build("legacy"), build(None)
    rows = []
    for index, text in enumerate(CASES, start=1):
        old = answer(legacy, text)
        new = answer(companion, text)
        rows.append({"id": index, "user": text, "legacy": old, "companion": new})
        print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
    (OUT / "results.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

    random.seed(7)
    lines = ["# 语气 A/B 盲评", "", "给更像朋友、更舒服的那条打勾；记下不舒服的地方。", "",
             "| # | 用户 | A | B | 更好 |", "|---|---|---|---|---|"]
    for row in rows:
        first, second = ("legacy", "companion") if random.random() < 0.5 else ("companion", "legacy")
        cell_a = row[first].replace("|", "｜").replace("\n", " ")
        cell_b = row[second].replace("|", "｜").replace("\n", " ")
        lines.append(f"| {row['id']} | {row['user']} | {cell_a} | {cell_b} |  |")
    (OUT / "sheet.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\nLEGACY   ", json.dumps(metrics([{"reply": r["legacy"]} for r in rows]), ensure_ascii=False))
    print("COMPANION", json.dumps(metrics([{"reply": r["companion"]} for r in rows]), ensure_ascii=False))
    print("sheet:", OUT / "sheet.md")


if __name__ == "__main__":
    main()
