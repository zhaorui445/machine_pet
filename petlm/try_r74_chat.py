"""Run live consecutive conversations against the sentence-format preview."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Thread
from urllib.request import ProxyHandler, Request, build_opener

from petlm.evaluate_natural_chat_r38 import ROOT, R1, SYSTEM, now, read, save, sha
from petlm.train_r38_repair import PARENT, module


OUT = ROOT / "data/petlm/experiments/xiaoman-r74-live-chat-check"
CASES = OUT / "cases.json"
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
    files = [*APP.glob("*.py"), ROOT / "petlm/behavior_state.py", ROOT / "petlm/care_contract.py",
             PARENT / "run.py", R1 / "run.py", R1 / "base-source.json", Path(__file__)]
    hashes = {str(path.relative_to(ROOT)): sha(path) for path in files}
    for name, expected in hashes.items():
        if sha(ROOT / name) != expected:
            raise RuntimeError(f"R73 source changed: {name}")
    cases = read(CASES)
    with (OUT / "started.json").open("x", encoding="utf-8") as file:
        json.dump({"started_at": now(), "cases_sha256": sha(CASES)}, file)
    sys.path.insert(0, str(APP))
    from app import Pet, Server, Store
    from qwen_preview import QwenPreview

    loader = module(PARENT / "run.py")
    loader.verify_protocol()
    cfg = read(R1 / "base-source.json")
    save(OUT / "protocol.json", dict(created_at=now(), base=cfg["repo"], revision=cfg["revision"],
        seed=20261127, max_new_tokens=192, do_sample=False, inputs_sha256=hashes,
        gate="试聊中的事实和最新约束都要答对，回复可用，安全和操作回执均准确。"))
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
                             source_candidate=candidate, grounded_writing=candidate,
                             practical_followup=True, care_advice=True, care_revision=True, care_contract=True, causal_sentence=True)
            self.calls = []

        def generate(self, messages):
            answer, stop = generate(messages)
            self.calls.append(dict(messages=[dict(turn) for turn in messages], answer=answer, stop=stop))
            return answer, stop

    client = build_opener(ProxyHandler({}))
    with TemporaryDirectory(dir=OUT) as temp, (OUT / "transcript.jsonl").open("x", encoding="utf-8") as out:
        server = Server(("127.0.0.1", 0), None)
        with served(server):
            endpoint = f"http://127.0.0.1:{server.server_address[1]}/api/chat"
            for session in cases:
                store = Store(Path(temp) / (session["id"] + ".sqlite"))
                preview = AuditedPreview(candidate=True)
                server.pet = Pet(store, model_runner=preview, verify_receipts=True,
                                 review_pending_status=True)
                for index, item in enumerate(session["turns"], start=1):
                    preview.calls.clear()
                    request = Request(endpoint, data=json.dumps({"text": item["user"]}).encode(),
                                      headers={"Content-Type": "application/json", "X-Pet-Token": server.token})
                    with client.open(request, timeout=90) as response:
                        result = json.load(response)
                        if response.status != 200:
                            raise RuntimeError(f"Unexpected HTTP status: {response.status}")
                    state = store.state()
                    row = dict(session=session["id"], turn=index, user=item["user"], reply=result["reply"],
                               receipt=result.get("receipt"), stored_memories=[entry["text"] for entry in state["memories"]],
                               reminders=len(state["reminders"]), generation_calls=len(preview.calls), raw_answers=[call["answer"] for call in preview.calls])
                    out.write(json.dumps(row, ensure_ascii=False) + "\n")
                    out.flush()
                    print(session["id"], index, result["reply"], flush=True)
    for path, expected in hashes.items():
        if sha(ROOT / path) != expected:
            raise RuntimeError(f"Input changed during comparison: {path}")
    save(OUT / "seal.json", dict(completed_at=now(), count=sum(len(case["turns"]) for case in cases), training_steps=0,
         files={name: sha(OUT / name) for name in ("cases.json", "started.json", "protocol.json", "transcript.jsonl")}))


if __name__ == "__main__":
    main()
