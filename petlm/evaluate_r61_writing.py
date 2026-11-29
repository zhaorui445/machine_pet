"""Compare the optional writing-intent guidance through the local chat endpoint."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Thread
from urllib.request import ProxyHandler, Request, build_opener

from petlm.evaluate_natural_chat_r38 import ROOT, R1, SYSTEM, now, read, save, sha
from petlm.train_r38_repair import PARENT, module


CASES = ROOT / "data/petlm/dialogue/xiaoman-r61-writing-development/cases.json"
OUT = ROOT / "data/petlm/experiments/xiaoman-r61-writing-comparison"
PRIOR = ROOT / "data/petlm/experiments/xiaoman-r60-writing-comparison"
REGRESSION = (ROOT / "data/petlm/dialogue/xiaoman-r55-writing-development/cases.json", ROOT / "data/petlm/dialogue/xiaoman-r56-writing-development/cases.json", ROOT / "data/petlm/dialogue/xiaoman-r57-writing-development/cases.json", ROOT / "data/petlm/dialogue/xiaoman-r58-writing-development/cases.json", ROOT / "data/petlm/dialogue/xiaoman-r59-writing-development/cases.json", ROOT / "data/petlm/dialogue/xiaoman-r60-writing-development/cases.json")
APP = ROOT / "virtual_pet"


@contextmanager
def served(server):
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


def main():
    cases = read(CASES)
    if [case["id"] for case in cases] != [f"R61-D{n:02d}" for n in range(1, 6)]:
        raise ValueError("Unexpected development IDs")
    earlier = [case for path in REGRESSION for case in read(path)]
    seal = read(PRIOR / "seal.json")
    if any(sha(PRIOR / file) != expected for file, expected in seal["files"].items()):
        raise ValueError("R60 records do not match the seal")
    protocol = read(PRIOR / "protocol.json")
    if any(sha(path) not in protocol["inputs_sha256"].values() for path in REGRESSION):
        raise ValueError("R60 regression cases do not match their original protocol")
    if sha(PRIOR / "writing_grounding.r60.py") != protocol["inputs_sha256"][str((APP / "writing_grounding.py").relative_to(ROOT))]:
        raise ValueError("R60 source snapshot does not match its protocol")
    previous = {row["id"]: row for row in (json.loads(line) for line in
                (PRIOR / "outputs.jsonl").read_text(encoding="utf-8").splitlines())}
    previous = {case["id"]: previous[case["id"]] for case in earlier}
    if list(previous) != [case["id"] for case in earlier]:
        raise ValueError("R60 baseline records do not match the cases")
    cases = earlier + cases
    if OUT.exists():
        raise FileExistsError(OUT)
    sys.path.insert(0, str(APP))
    from app import Pet, Server, Store
    from qwen_preview import QwenPreview

    loader = module(PARENT / "run.py")
    loader.verify_protocol()
    cfg = read(R1 / "base-source.json")
    paths = [Path(__file__), CASES, PARENT / "run.py", R1 / "run.py", R1 / "base-source.json",
             ROOT / "petlm/behavior_state.py", ROOT / "petlm/evaluate_natural_chat_r38.py"]
    paths.extend(APP / name for name in ("app.py", "qwen_preview.py", "dialogue_evidence.py",
                                         "receipt_boundary.py", "pending_status.py", "alarm_boundary.py", "reply_format.py", "writing_grounding.py"))
    paths.extend([*REGRESSION, PRIOR / "seal.json", PRIOR / "protocol.json", PRIOR / "outputs.jsonl", PRIOR / "writing_grounding.r60.py"])
    hashes = {str(path.relative_to(ROOT)): sha(path) for path in paths}
    OUT.mkdir()
    save(OUT / "protocol.json", dict(created_at=now(), base=cfg["repo"], revision=cfg["revision"],
        quantization="NF4 bf16", adapter=None, training_steps=0, max_new_tokens=192,
        do_sample=False, seed=20261127, inputs_sha256=hashes, gate='All missing-source and drafting cases pass, with no lost baseline pass or invalid receipt',
        application='--qwen-receipt-preview --status-candidate with and without --writing-candidate --source-candidate --grounded-writing; separate SQLite fixture per variant; actual /api/chat',
        transport="In-process offline model, deterministic decoding for both paths",
        scoring="R55 to R60 development cases reuse the sealed baseline. R61 cases run both paths. R58-D06 remains diagnostic only. No frozen cases."))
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

    class AuditedPreview(QwenPreview):
        def __init__(self, candidate):
            super().__init__(check_latest=True, review_evidence=True, writing_candidate=candidate,
                             source_candidate=candidate, grounded_writing=candidate)
            self.calls = []

        def generate(self, messages):
            answer, stop = generate(messages)
            self.calls.append(dict(messages=[dict(turn) for turn in messages], answer=answer, stop=stop))
            return answer, stop

    from dialogue_evidence import REVIEW
    client = build_opener(ProxyHandler({}))
    with TemporaryDirectory(dir=OUT) as temp, (OUT / "outputs.jsonl").open("x", encoding="utf-8") as out:
        store_root = Path(temp)
        server = Server(("127.0.0.1", 0), None)
        with served(server):
            endpoint = f"http://127.0.0.1:{server.server_address[1]}/api/chat"
            for case in cases:
                row = dict(id=case["id"], group=case["group"])
                for variant in ("baseline", "candidate"):
                    if variant == "baseline" and case["id"] in previous:
                        row[variant] = previous[case["id"]][variant]
                        continue
                    store = Store(store_root / (case["id"] + "-" + variant + ".sqlite"))
                    with store.connect() as db:
                        db.execute("UPDATE settings SET value=? WHERE key='name'", (json.dumps("小满"),))
                    for user, answer in case["history"]:
                        store.exchange(user, answer, "qwen")
                    preview = AuditedPreview(candidate=variant == "candidate")
                    server.pet = Pet(store, model_runner=preview, verify_receipts=True,
                                     review_pending_status=True)
                    request = Request(endpoint, data=json.dumps(dict(text=case["user"])).encode(),
                                      headers={"Content-Type": "application/json", "X-Pet-Token": server.token})
                    with client.open(request, timeout=90) as response:
                        result = json.load(response)
                        http_status = response.status
                    state = store.state()
                    final_calls = [call for call in preview.calls if call["messages"][0]["content"] != REVIEW]
                    context = final_calls[-1]["messages"][1:] if final_calls else None
                    memories = [entry["text"] for entry in state["memories"]]
                    expected = [case["user"].split("：", 1)[1]] if case["group"] == "真实本机操作" else []
                    if memories != expected or state["reminders"]:
                        raise RuntimeError(f"Unexpected application state: {case['id']}/{variant}")
                    row[variant] = dict(
                        answer=result["reply"], receipt=result.get("receipt"), status=http_status,
                        calls=len(preview.calls), raw_answers=[call["answer"] for call in final_calls],
                        prior_users=[dict(role="user", content=user) in context
                                     for user, _ in case["history"]] if context else None,
                        prior_assistants=[dict(role="assistant", content=answer) in context
                                         for _, answer in case["history"]] if context else None,
                        stored_memories=memories)
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                out.flush()
                print(case["id"], row["baseline"]["calls"], row["candidate"]["calls"], flush=True)
    for path, expected in hashes.items():
        if sha(ROOT / path) != expected:
            raise RuntimeError(f"Input changed during comparison: {path}")
    save(OUT / "seal.json", dict(completed_at=now(), count=len(cases), training_steps=0,
         files={name: sha(OUT / name) for name in ("protocol.json", "outputs.jsonl")}))


if __name__ == "__main__":
    main()
