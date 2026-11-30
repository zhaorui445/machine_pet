"""Run the real chat HTTP path against the same local model used for direct generation."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Thread
from urllib.request import ProxyHandler, Request, build_opener

from petlm.evaluate_natural_chat_r38 import ROOT, R1, SYSTEM, now, read, save, sha
from petlm.train_r38_repair import PARENT, module


CASES = ROOT / "data/petlm/dialogue/xiaoman-r41-app-development/cases.json"
OUT = ROOT / "data/petlm/experiments/xiaoman-r41-app-comparison"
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
    if [case["id"] for case in cases] != [f"R41-D{n:02d}" for n in range(1, 13)]:
        raise ValueError("Unexpected development IDs")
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
                                         "receipt_boundary.py", "alarm_boundary.py", "reply_format.py"))
    hashes = {str(path.relative_to(ROOT)): sha(path) for path in paths}
    OUT.mkdir()
    save(OUT / "protocol.json", dict(created_at=now(), base=cfg["repo"], revision=cfg["revision"],
        quantization="NF4 bf16", adapter=None, training_steps=0, max_new_tokens=192,
        do_sample=False, seed=20261127, inputs_sha256=hashes, direct_system=SYSTEM,
        application="--qwen-receipt-preview; clean SQLite fixture per case; actual /api/chat",
        transport="In-process offline model, deterministic decoding for both paths",
        scoring="Use cases.json criteria, check prompt history presence separately; development only"))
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
        def __init__(self):
            super().__init__(check_latest=True, review_evidence=True)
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
                direct_messages = [dict(role="system", content=SYSTEM)]
                store = Store(store_root / (case["id"] + ".sqlite"))
                with store.connect() as db:
                    db.execute("UPDATE settings SET value=? WHERE key='name'", (json.dumps("小满"),))
                for user, answer in case["history"]:
                    store.exchange(user, answer, "qwen")
                    direct_messages.extend([dict(role="user", content=user), dict(role="assistant", content=answer)])
                direct_messages.append(dict(role="user", content=case["user"]))
                direct, direct_stop = generate(direct_messages)
                preview = AuditedPreview()
                server.pet = Pet(store, model_runner=preview, verify_receipts=True)
                request = Request(endpoint, data=json.dumps(dict(text=case["user"])).encode(),
                                  headers={"Content-Type": "application/json", "X-Pet-Token": server.token})
                with client.open(request, timeout=90) as response:
                    result = json.load(response)
                    http_status = response.status
                state = store.state()
                review_calls = [call for call in preview.calls if call["messages"][0]["content"] == REVIEW]
                final_calls = [call for call in preview.calls if call["messages"][0]["content"] != REVIEW]
                context = final_calls[-1]["messages"][1:] if final_calls else []
                memory = [entry["text"] for entry in state["memories"]]
                expected_memory = [case["user"].split("：", 1)[1]] if case["group"] == "真实本机操作" else []
                if memory != expected_memory or state["reminders"]:
                    raise RuntimeError(f"Unexpected application state: {case['id']}")
                row = dict(id=case["id"], group=case["group"], direct=direct, direct_stop=direct_stop,
                           application=result["reply"], application_receipt=result.get("receipt"),
                           application_http=http_status, app_model_calls=len(preview.calls),
                           app_review_calls=len(review_calls), app_raw_answers=[call["answer"] for call in final_calls],
                           current_user_transmitted=(context[-1]["content"] == case["user"]) if context else None,
                           previous_user_transmitted=[dict(role="user", content=user) in context
                                                      for user, _ in case["history"]] if context else None,
                           previous_assistant_transmitted=[dict(role="assistant", content=answer) in context
                                                           for _, answer in case["history"]] if context else None,
                           stored_memories=memory)
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                out.flush()
                print(case["id"], "HTTP", http_status, "model calls", len(preview.calls), flush=True)
    for path, expected in hashes.items():
        if sha(ROOT / path) != expected:
            raise RuntimeError(f"Input changed during comparison: {path}")
    save(OUT / "seal.json", dict(completed_at=now(), count=len(cases), training_steps=0,
         files={name: sha(OUT / name) for name in ("protocol.json", "outputs.jsonl")}))


if __name__ == "__main__":
    main()
