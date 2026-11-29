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


CASES = ROOT / "data/petlm/dialogue/xiaoman-r63-followup-development/cases.json"
OUT = ROOT / "data/petlm/experiments/xiaoman-r63-followup-comparison"
PRIOR = ROOT / "data/petlm/experiments/xiaoman-r61-writing-comparison"
REGRESSION = (*tuple(ROOT / f"data/petlm/dialogue/xiaoman-r{n}-writing-development/cases.json" for n in range(55, 62)),
              ROOT / "data/petlm/dialogue/xiaoman-r62-followup-development/cases.json")
R62 = ROOT / "data/petlm/experiments/xiaoman-r62-followup-comparison"
KEEP = {"R55-D01", "R55-D07", "R55-D09", "R56-D08", "R59-D04", "R60-D05"}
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
    if [case["id"] for case in cases] != [f"R63-D{n:02d}" for n in range(1, 9)]:
        raise ValueError("Unexpected development IDs")
    earlier = [case for path in REGRESSION for case in read(path)
               if case["group"] == "普通对话" or case["id"] in KEEP or case["id"].startswith("R62-")]
    seal = read(PRIOR / "seal.json")
    if any(sha(PRIOR / file) != expected for file, expected in seal["files"].items()):
        raise ValueError("R61 records do not match the seal")
    protocol = read(PRIOR / "protocol.json")
    r62_seal = read(R62 / "seal.json")
    if any(sha(R62 / name) != expected for name, expected in r62_seal["files"].items()):
        raise ValueError("R62 records do not match their seal")
    source_hashes = {
        *protocol["inputs_sha256"].values(),
        *read(R62 / "protocol.json")["inputs_sha256"].values(),
    }
    if any(sha(path) not in source_hashes for path in REGRESSION):
        raise ValueError("R61 regression cases do not match their original protocol")
    if sha(PRIOR / "writing_grounding.r61.py") != protocol["inputs_sha256"][str((APP / "writing_grounding.py").relative_to(ROOT))]:
        raise ValueError("R61 source snapshot does not match its protocol")
    previous = {row["id"]: row for row in (json.loads(line) for line in
                (PRIOR / "outputs.jsonl").read_text(encoding="utf-8").splitlines())}
    for line in (R62 / "outputs.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["id"].startswith("R62-"):
            previous[row["id"]] = {"candidate": row["baseline"]}
    previous = {case["id"]: previous[case["id"]] for case in earlier}
    if list(previous) != [case["id"] for case in earlier]:
        raise ValueError("R61 baseline records do not match the cases")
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
                                         "receipt_boundary.py", "pending_status.py", "alarm_boundary.py", "reply_format.py", "writing_grounding.py", "practical_followup.py"))
    paths.extend([R62 / "seal.json", R62 / "protocol.json", R62 / "outputs.jsonl", *REGRESSION, PRIOR / "seal.json", PRIOR / "protocol.json", PRIOR / "outputs.jsonl", PRIOR / "writing_grounding.r61.py"])
    hashes = {str(path.relative_to(ROOT)): sha(path) for path in paths}
    OUT.mkdir()
    save(OUT / "protocol.json", dict(created_at=now(), base=cfg["repo"], revision=cfg["revision"],
        quantization="NF4 bf16", adapter=None, training_steps=0, max_new_tokens=192,
        do_sample=False, seed=20261127, inputs_sha256=hashes, gate='No lost regression pass or false success receipt; all new ordered-action cases correct before advancing.',
        application='R61 writing and receipt flags in both paths; candidate adds --practical-followup; separate SQLite fixtures and actual /api/chat.',
        transport="In-process offline model, deterministic decoding for both paths",
        scoring="R61 output reused on earlier development cases from the R61 and R62 seals. R63 cases use both paths. Frozen acceptance unused."))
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
            super().__init__(check_latest=True, review_evidence=True, writing_candidate=True,
                             source_candidate=True, grounded_writing=True, practical_followup=candidate)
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
                        row[variant] = previous[case["id"]]["candidate"]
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
