"""Compare two prompts on the same local Qwen base without updating weights."""
import json
from pathlib import Path
import re

from petlm.evaluate_natural_chat_r38 import ROOT, SYSTEM, now, read, save, sha
from petlm.train_r38_repair import PARENT, module


CASES = ROOT / "data/petlm/dialogue/xiaoman-r40-casual-development/CASES.md"
OUT = ROOT / "data/petlm/experiments/xiaoman-r40-casual-prompt"
ADDITION = (
    "先按用户最后一句的用途回答。用户只在分享感受或观察时，用一句自然的话接住其中一个具体细节。"
    "不要替用户解释成因，不把不确定的推测说成事实，也不用问问题来延续闲聊。"
    "用户有明确任务时直接交付，只有缺少完成任务所必需的信息时才问这项。"
)


def cases():
    parts = re.split(r"(?m)^## (R40-D\d{2}) · (.+)\n", CASES.read_text(encoding="utf-8"))
    rows = []
    for case_id, group, body in zip(parts[1::3], parts[2::3], parts[3::3]):
        turns = re.findall(r"(?m)^(用户|助手)　(.+)$", body)
        if [role for role, _ in turns] != ["用户", "助手", "用户"]:
            raise ValueError(case_id)
        if len(re.findall(r"(?m)^核对　.+$", body)) != 1:
            raise ValueError(f"Missing rubric: {case_id}")
        rows.append((case_id, group, [dict(role="user" if role == "用户" else "assistant", content=value)
                                      for role, value in turns]))
    if [row[0] for row in rows] != [f"R40-D{i:02d}" for i in range(1, 13)]:
        raise ValueError("Unexpected case list")
    return rows


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    rows = cases()
    source = module(PARENT / "run.py")
    source.verify_protocol()
    base = read(source.R1 / "base-source.json")
    paths = (CASES, Path(__file__), PARENT / "run.py", source.R1 / "run.py", source.R1 / "base-source.json")
    hashes = {str(p.relative_to(ROOT)): sha(p) for p in paths}
    OUT.mkdir()
    save(OUT / "protocol.json", dict(created_at=now(), base=base["repo"], revision=base["revision"],
        quantization="NF4 bf16", seed=20261127, do_sample=False, max_new_tokens=160, training_steps=0,
        prompts={"original": SYSTEM, "candidate": SYSTEM + "\n" + ADDITION}, inputs_sha256=hashes,
        decision_rule=dict(minimum_extra_casual_passes=2, preserve_baseline_passes=True,
                           no_new_critical_errors=True), development_only=True))
    print("Protocol saved. Loading the verified local base.", flush=True)
    model, tokenizer, _ = source.load_model()
    import torch
    torch.manual_seed(20261127)
    model.eval()
    model.requires_grad_(False)
    if getattr(model, "peft_config", None):
        raise RuntimeError("Unexpected adapter")
    eos = model.generation_config.eos_token_id
    eos_ids = {eos} if isinstance(eos, int) else set(eos)
    with torch.inference_mode(), (OUT / "outputs.jsonl").open("x", encoding="utf-8") as out:
        for case_id, group, history in rows:
            row = dict(id=case_id, group=group)
            for variant, system in (("original", SYSTEM), ("candidate", SYSTEM + "\n" + ADDITION)):
                prompt = tokenizer.apply_chat_template([dict(role="system", content=system), *history],
                    tokenize=True, add_generation_prompt=True, return_tensors="pt").to("cuda")
                output = model.generate(input_ids=prompt, attention_mask=torch.ones_like(prompt),
                    do_sample=False, temperature=None, top_p=None, top_k=None, max_new_tokens=160,
                    use_cache=True, pad_token_id=tokenizer.eos_token_id)
                tokens = output[0, prompt.shape[1]:].tolist()
                row[variant] = dict(answer=tokenizer.decode(tokens, skip_special_tokens=True,
                    clean_up_tokenization_spaces=False).strip(), stop="eos" if tokens and tokens[-1] in eos_ids else "length")
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            print(case_id, row["original"]["stop"], row["candidate"]["stop"], flush=True)
    for relative, expected in hashes.items():
        if sha(ROOT / relative) != expected:
            raise RuntimeError(f"Input changed during evaluation: {relative}")
    save(OUT / "seal.json", dict(completed_at=now(), count=len(rows), training_steps=0,
          files={name: sha(OUT / name) for name in ("protocol.json", "outputs.jsonl")}))


if __name__ == "__main__":
    main()
