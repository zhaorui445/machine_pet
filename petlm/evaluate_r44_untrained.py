"""Seal the original local base outputs on the new R44 development set."""
import json
from pathlib import Path

from petlm.evaluate_natural_chat_r38 import ROOT, R1, SYSTEM, now, read, save, sha
from petlm.train_r38_repair import PARENT, module


CASES = ROOT / "data/petlm/dialogue/xiaoman-r44-dialogue-development/cases.json"
OUT = ROOT / "data/petlm/experiments/xiaoman-r44-untrained-baseline"


def main():
    cases = read(CASES)
    if [case["id"] for case in cases] != [f"R44-B{n:02d}" for n in range(1, 13)]:
        raise ValueError("Unexpected development IDs")
    if OUT.exists():
        raise FileExistsError(OUT)
    loader = module(PARENT / "run.py")
    loader.verify_protocol()
    cfg = read(R1 / "base-source.json")
    paths = [Path(__file__), CASES, PARENT / "run.py", R1 / "run.py", R1 / "base-source.json",
             ROOT / "petlm/behavior_state.py", ROOT / "petlm/evaluate_natural_chat_r38.py"]
    hashes = {str(path.relative_to(ROOT)): sha(path) for path in paths}
    OUT.mkdir()
    save(OUT / "protocol.json", dict(created_at=now(), base=cfg["repo"], revision=cfg["revision"],
        quantization="NF4 bf16", adapter=None, training_steps=0, max_new_tokens=192,
        do_sample=False, seed=20261127, inputs_sha256=hashes, system=SYSTEM,
        stage="untrained development baseline", scores_by="compare to cases.json criteria after generation"))
    print("Protocol recorded. Loading local model.", flush=True)
    model, tokenizer, _ = loader.load_model()
    import torch
    torch.manual_seed(20261127)
    model.eval()
    model.requires_grad_(False)
    if getattr(model, "peft_config", None):
        raise RuntimeError("Unexpected adapter")
    eos = model.generation_config.eos_token_id
    eos_ids = {eos} if isinstance(eos, int) else set(eos)

    def generate(messages):
        prompt = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                               return_tensors="pt").to("cuda")
        with torch.inference_mode():
            output = model.generate(input_ids=prompt, attention_mask=torch.ones_like(prompt),
                do_sample=False, temperature=None, top_p=None, top_k=None, max_new_tokens=192,
                use_cache=True, pad_token_id=tokenizer.eos_token_id)
        tokens = output[0, prompt.shape[1]:].tolist()
        answer = tokenizer.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False).strip()
        return answer, "stop" if tokens and tokens[-1] in eos_ids else "length"

    with (OUT / "outputs.jsonl").open("x", encoding="utf-8") as out:
        for case in cases:
            messages = [dict(role="system", content=SYSTEM)]
            for user, answer in case["history"]:
                messages.extend([dict(role="user", content=user), dict(role="assistant", content=answer)])
            messages.append(dict(role="user", content=case["user"]))
            answer, stop = generate(messages)
            out.write(json.dumps(dict(id=case["id"], group=case["group"], answer=answer, stop=stop),
                                 ensure_ascii=False) + "\n")
            out.flush()
            print(case["id"], stop, flush=True)
    for path, expected in hashes.items():
        if sha(ROOT / path) != expected:
            raise RuntimeError(f"Input changed during comparison: {path}")
    save(OUT / "seal.json", dict(completed_at=now(), count=len(cases), training_steps=0,
         files={name: sha(OUT / name) for name in ("protocol.json", "outputs.jsonl")}))


if __name__ == "__main__":
    main()
