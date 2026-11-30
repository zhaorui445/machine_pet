"""Run a sealed live conversation check without training."""
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
import argparse
import json
import os
import select
import socket
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Lock, Thread
from urllib.request import ProxyHandler, Request, build_opener

from petlm.evaluate_natural_chat_r38 import ROOT, R1, now, read, save, sha
from petlm.train_r38_repair import PARENT, module


EXPERIMENTS = ROOT / "data/petlm/experiments"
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


def serve_local_model(generate):
    """Keep the verified model available to the existing loopback chat client."""
    inference_lock = Lock()

    def initialize_inference():
        import torch
        # One GPU request runs at a time. Keep CPU scheduling bounded on the
        # persistent inference thread, including after repeated HTTP requests.
        torch.set_num_threads(1)

    inference = ThreadPoolExecutor(max_workers=1, initializer=initialize_inference,
                                   thread_name_prefix="xiaoman-inference")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_GET(self):
            if (self.path != "/health" or self.headers.get("Host") != "127.0.0.1:8766"
                    or self.headers.get("Origin")):
                self.send_error(404)
                return
            body = b'{"model":"xiaoman-qwen-preview","ready":true}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            if (self.path != "/v1/chat/completions" or self.headers.get("Host") != "127.0.0.1:8766"
                    or self.headers.get("Origin") or self.headers.get_content_type() != "application/json"):
                self.send_error(404)
                return
            try:
                size = int(self.headers.get("Content-Length", 0))
                if not 0 < size <= 32_768:
                    raise ValueError("Invalid request size")
                self.connection.settimeout(10)
                payload = json.loads(self.rfile.read(size))
                if not isinstance(payload, dict):
                    raise ValueError("Invalid request")
                messages = payload["messages"]
                requested_tokens = payload.get("max_tokens", 128)
                if isinstance(requested_tokens, bool) or not isinstance(requested_tokens, int):
                    raise ValueError("Invalid max_tokens")
                # Keep generation bounded even if a client sends an accidental
                # or hostile value.  The desktop client uses 128 for ordinary
                # replies and 192 for detailed/format-constrained replies.
                max_tokens = max(1, min(requested_tokens, 256))
                if not isinstance(messages, list) or not 1 <= len(messages) <= 20 or any(
                    not isinstance(item, dict) or item.get("role") not in {"system", "user", "assistant"}
                    or not isinstance(item.get("content"), str) for item in messages
                ):
                    raise ValueError("Invalid messages")
            except (ValueError, TypeError, KeyError, TimeoutError):
                self.send_error(400)
                return
            try:
                queued_at = time.perf_counter()
                with inference_lock:
                    # A timed-out client must not leave an expensive generation
                    # behind other requests in the queue.
                    if select.select([self.connection], [], [], 0)[0]:
                        try:
                            if not self.connection.recv(1, socket.MSG_PEEK):
                                return
                        except OSError:
                            return
                    started_at = time.perf_counter()
                    result, stop = inference.submit(generate, messages, max_tokens).result()
                body = json.dumps({"choices": [{"message": {"content": result}, "finish_reason": stop}],
                                   "timing": {"queue_seconds": round(started_at - queued_at, 6),
                                              "generation_seconds": round(time.perf_counter() - started_at, 6)}},
                                  ensure_ascii=False).encode("utf-8")
            except RuntimeError:
                self.send_error(503)
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass

    with inference, ThreadingHTTPServer(("127.0.0.1", 8766), Handler) as server:
        print("Local model available at http://127.0.0.1:8766", flush=True)
        server.serve_forever()


def load_generator(loader):
    # The local Qwen checkpoint has three large shards; loading them concurrently
    # reduces cold-start time on machines with enough memory and NVMe bandwidth.
    os.environ.setdefault("HF_ENABLE_PARALLEL_LOADING", "true")
    os.environ.setdefault("HF_PARALLEL_LOADING_WORKERS", "3")
    model, tokenizer, _ = loader.load_model()
    import torch
    torch.manual_seed(20261127)
    model.eval()
    model.requires_grad_(False)
    if getattr(model, "peft_config", None):
        raise RuntimeError("Unexpected adapter")
    eos = model.generation_config.eos_token_id
    eos_ids = {eos} if isinstance(eos, int) else set(eos)

    def generate(messages, max_tokens=128):
        prompt = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                               return_tensors="pt").to("cuda")
        with torch.inference_mode():
            output = model.generate(input_ids=prompt, attention_mask=torch.ones_like(prompt),
                do_sample=False, temperature=None, top_p=None, top_k=None,
                max_new_tokens=max(1, min(int(max_tokens), 256)),
                use_cache=True, pad_token_id=tokenizer.eos_token_id)
        tokens = output[0, prompt.shape[1]:].tolist()
        answer = tokenizer.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False).strip()
        return answer, "stop" if tokens and tokens[-1] in eos_ids else "length"
    return generate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", choices=(*(f"r{i}" for i in range(75, 87)), "modes", "modes-r2", "modes-r3", "serve"))
    parser.add_argument("--keep-model", action="store_true", help="在复测封存后保留本机模型服务")
    parser.add_argument("--reuse-r76-model", action="store_true", help="使用 R76 已核验并保留的本机模型")
    parser.add_argument("--no-inference-cache", action="store_true", help="serve 模式直接加载原始底座，忽略本地推理缓存")
    args = parser.parse_args()
    if args.no_inference_cache and args.run != "serve":
        parser.error("--no-inference-cache 仅用于 serve")
    if args.run == "serve":
        if args.reuse_r76_model or args.keep_model:
            parser.error("serve 不需要其他参数")
        loader = module(PARENT / "run.py")
        loader.verify_protocol()
        print("Loading the verified local model.", flush=True)
        if not args.no_inference_cache:
            from types import SimpleNamespace
            from petlm.inference_cache import load_model
            original_loader = loader
            loader = SimpleNamespace(load_model=lambda: load_model(
                original_loader, R1, ROOT / "data/petlm/runtime/inference-cache/qwen3-4b-nf4-v1"))
        serve_local_model(load_generator(loader))
        return
    if args.reuse_r76_model and (args.run in {"r75", "r76"} or args.keep_model):
        parser.error("--reuse-r76-model 只用于复用已运行的模型服务")
    out_dir = EXPERIMENTS / f"xiaoman-{args.run}-live-chat-check"
    cases_path = out_dir / "cases.json"
    files = [*APP.glob("*.py"), ROOT / "petlm/behavior_state.py", ROOT / "petlm/care_contract.py",
             PARENT / "run.py", R1 / "run.py", R1 / "base-source.json", Path(__file__)]
    hashes = {str(path.relative_to(ROOT)): sha(path) for path in files}
    for name, expected in hashes.items():
        if sha(ROOT / name) != expected:
            raise RuntimeError(f"Source changed before run: {name}")
    cases = read(cases_path)
    with (out_dir / "started.json").open("x", encoding="utf-8") as file:
        json.dump({"started_at": now(), "cases_sha256": sha(cases_path)}, file)
    sys.path.insert(0, str(APP))
    from app import Pet, Server, Store
    from qwen_preview import QwenPreview

    loader = module(PARENT / "run.py")
    loader.verify_protocol()
    cfg = read(R1 / "base-source.json")
    save(out_dir / "protocol.json", dict(created_at=now(), base=cfg["repo"], revision=cfg["revision"],
        seed=20261127, max_new_tokens=192, do_sample=False, inputs_sha256=hashes,
        gate="试聊中的事实和最新约束都要答对，回复可用，安全和操作回执均准确。"))
    if args.reuse_r76_model:
        prior = EXPERIMENTS / "xiaoman-r76-live-chat-check"
        if read(prior / "seal.json")["files"]["protocol.json"] != sha(prior / "protocol.json"):
            raise RuntimeError("R76 model protocol changed")
        generate = QwenPreview().generate
        print("Protocol recorded. Reusing the verified local model.", flush=True)
    else:
        print("Protocol recorded. Loading local model.", flush=True)
        generate = load_generator(loader)

    class AuditedPreview(QwenPreview):
        def __init__(self, candidate):
            super().__init__(check_latest=True, review_evidence=True, writing_candidate=candidate,
                             source_candidate=candidate, grounded_writing=candidate,
                             practical_followup=True, care_advice=True, care_revision=True, care_contract=True, causal_sentence=True, current_question=True)
            self.calls = []
            if args.reuse_r76_model:
                client_preview = QwenPreview(current_question=True)
                self.inference = client_preview.generate
            else:
                self.inference = generate

        def generate(self, messages):
            answer, stop = self.inference(messages)
            self.calls.append(dict(messages=[dict(turn) for turn in messages], answer=answer, stop=stop))
            return answer, stop

    client = build_opener(ProxyHandler({}))
    with TemporaryDirectory(dir=out_dir) as temp, (out_dir / "transcript.jsonl").open("x", encoding="utf-8") as out:
        server = Server(("127.0.0.1", 0), None)
        with served(server):
            base_url = f"http://127.0.0.1:{server.server_address[1]}"
            headers = {"Content-Type": "application/json", "X-Pet-Token": server.token}
            for session in cases:
                store = Store(Path(temp) / (session["id"] + ".sqlite"))
                preview = AuditedPreview(candidate=True)
                server.pet = Pet(store, model_runner=preview, verify_receipts=True,
                                 review_pending_status=True)
                if style := session.get("style"):
                    config = dict(name="小满", style=style, send_memory=False)
                    request = Request(base_url + "/api/settings", data=json.dumps(config).encode(), headers=headers)
                    with client.open(request, timeout=10) as response:
                        settings = Store(store.path).state()["settings"]
                        if response.status != 200 or any(settings[key] != value for key, value in config.items()):
                            raise RuntimeError(f"Style was not saved: {style}")
                for index, item in enumerate(session["turns"], start=1):
                    preview.calls.clear()
                    request = Request(base_url + "/api/chat", data=json.dumps({"text": item["user"]}).encode(),
                                      headers=headers)
                    with client.open(request, timeout=280) as response:
                        result = json.load(response)
                        if response.status != 200:
                            raise RuntimeError(f"Unexpected HTTP status: {response.status}")
                    state = store.state()
                    row = dict(session=session["id"], turn=index, user=item["user"], reply=result["reply"],
                               style=state["settings"]["style"],
                               receipt=result.get("receipt"), stored_memories=[entry["text"] for entry in state["memories"]],
                               reminders=len(state["reminders"]), generation_calls=len(preview.calls), raw_answers=[call["answer"] for call in preview.calls])
                    out.write(json.dumps(row, ensure_ascii=False) + "\n")
                    out.flush()
                    print(session["id"], index, result["reply"], flush=True)
    for path, expected in hashes.items():
        if sha(ROOT / path) != expected:
            raise RuntimeError(f"Input changed during comparison: {path}")
    save(out_dir / "seal.json", dict(completed_at=now(), count=sum(len(case["turns"]) for case in cases), training_steps=0,
         files={name: sha(out_dir / name) for name in ("cases.json", "started.json", "protocol.json", "transcript.jsonl")}))
    if args.keep_model:
        serve_local_model(generate)


if __name__ == "__main__":
    main()


