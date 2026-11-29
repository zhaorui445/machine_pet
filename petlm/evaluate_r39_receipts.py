"""Compare the offline Qwen base with the local receipt-enabled app."""
import argparse
import importlib.util
import json
from pathlib import Path
import re
import sys
import tempfile

from petlm.evaluate_natural_chat_r38 import ROOT, R1, SYSTEM, now, save, sha


CASES = ROOT / "data/petlm/dialogue/xiaoman-r39-development/REVIEW.md"
OUT = ROOT / "data/petlm/experiments/xiaoman-r39-receipt-comparison"


def read_cases():
    sections = re.split(r"(?m)^## (R39-D\d+) · (.+)\n", CASES.read_text(encoding="utf-8"))
    rows = []
    for case_id, topic, body in zip(sections[1::3], sections[2::3], sections[3::3]):
        messages = re.findall(r"(?m)^(用户|助手)　(.+)$", body.split("\n## ", 1)[0])
        if [role for role, _ in messages] != ["用户", "助手", "用户"]:
            raise ValueError(f"Invalid dialogue: {case_id}")
        rows.append((case_id, topic, *(text for _, text in messages)))
    if [row[0] for row in rows] != [f"R39-D{number:02d}" for number in range(1, 9)]:
        raise ValueError("Unexpected case set")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-cases", action="store_true")
    arguments = parser.parse_args()
    cases = read_cases()
    if arguments.check_cases:
        print(f"Checked {len(cases)} cases")
        return
    if OUT.exists():
        raise FileExistsError(OUT)
    source = R1 / "base-source.json"
    spec = importlib.util.spec_from_file_location("r39_base_loader", R1 / "run.py")
    loader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loader)
    loader.setup()
    import torch
    import transformers

    print("Loading verified local base...", flush=True)
    model, tokenizer = loader.load_full()
    if getattr(model, "peft_config", None):
        raise RuntimeError("Adapter unexpectedly loaded")
    torch.manual_seed(20261127)
    model.eval()
    model.requires_grad_(False)
    eos = model.generation_config.eos_token_id
    eos_ids = {eos} if isinstance(eos, int) else set(eos)

    def generate(messages):
        prompt = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                               return_tensors="pt").to("cuda")
        with torch.inference_mode():
            output = model.generate(input_ids=prompt, attention_mask=torch.ones_like(prompt),
                do_sample=False, temperature=None, top_p=None, top_k=None, use_cache=True,
                max_new_tokens=160, pad_token_id=tokenizer.eos_token_id)
        tokens = output[0, prompt.shape[1]:].tolist()
        stop = "eos" if tokens and tokens[-1] in eos_ids else "length"
        return tokenizer.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False).strip(), stop

    sys.path.insert(0, str(ROOT / "virtual_pet"))
    from app import Pet, Store
    from qwen_preview import QwenPreview
    from receipt_boundary import reported_status_reply

    class OfflineQwenPreview(QwenPreview):
        def generate(self, messages):
            self.calls += 1
            answer, stop = generate(messages)
            return answer, "stop" if stop == "eos" else stop

    cfg = json.loads(source.read_text(encoding="utf-8-sig"))
    paths = [CASES, source, R1 / "run.py", Path(__file__)]
    paths.extend(ROOT / "virtual_pet" / name for name in
                 ("app.py", "receipt_boundary.py", "qwen_preview.py", "dialogue_evidence.py", "alarm_boundary.py"))
    hashes = {str(path.resolve().relative_to(ROOT)): sha(path) for path in paths}
    OUT.mkdir()
    save(OUT / "protocol.json", dict(created_at=now(), model=cfg["repo"], revision=cfg["revision"],
        torch_version=torch.__version__, transformers_version=transformers.__version__,
        quantization="NF4 bf16", seed=20261127, adapter=None, model_updates=0,
        do_sample=False, max_new_tokens=160, evidence_labels_in_prompt=False, paths_sha256=hashes,
        baseline_system=SYSTEM, app_settings="QwenPreview(check_latest=True, review_evidence=True); Pet(verify_receipts=True)",
        app_transport="in-process offline GPU, same model and decode limits as baseline",
        app_history="scripted prior user+assistant pair, separate disposable SQLite store per case"))
    with tempfile.TemporaryDirectory(dir=OUT) as testing, (OUT / "outputs.jsonl").open("x", encoding="utf-8") as stream:
        for case_id, topic, prior_user, prior_reply, user in cases:
            baseline, stop = generate([dict(role="system", content=SYSTEM),
                dict(role="user", content=prior_user), dict(role="assistant", content=prior_reply),
                dict(role="user", content=user)])
            scenario = Store(Path(testing) / f"{case_id}.sqlite")
            scenario.exchange(prior_user, prior_reply, "qwen")
            preview = OfflineQwenPreview(check_latest=True, review_evidence=True)
            preview.calls = 0
            pet = Pet(scenario, model_runner=preview, verify_receipts=True)
            app = pet.chat(user)
            state = scenario.state()
            if state["memories"] or state["reminders"]:
                raise RuntimeError(f"Unexpected operation in {case_id}")
            expected_boundary = reported_status_reply([(prior_user, prior_reply)], user)
            row = dict(id=case_id, topic=topic, baseline=baseline, baseline_stop=stop,
                       application=app["reply"], app_model_calls=preview.calls, app_receipt=app.get("receipt"),
                       used_status_boundary=expected_boundary is not None and app["reply"] == expected_boundary)
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()
            print(case_id, "model_calls=", preview.calls, flush=True)
    for path, expected in hashes.items():
        if sha(ROOT / path) != expected:
            raise RuntimeError(f"Input changed during the comparison: {path}")
    save(OUT / "seal.json", dict(completed_at=now(), count=len(cases), training_steps=0,
        files={name: sha(OUT / name) for name in ("protocol.json", "outputs.jsonl")}))


if __name__ == "__main__":
    main()
