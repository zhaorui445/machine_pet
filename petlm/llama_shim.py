# -*- coding: utf-8 -*-
"""Keep the pet's model interface unchanged while llama.cpp serves the GGUF.

Modes:
  --backend llama   load the GGUF in-process with llama-cpp-python
  --backend proxy   forward to an OpenAI-compatible upstream (default)

Both modes expose exactly what the app expects: GET /health returns
{"model":"xiaoman-qwen-preview","ready":true} and POST /v1/chat/completions
answers in OpenAI format.
"""
import argparse
import json
import sys
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

OPENER = build_opener(ProxyHandler({}))


def make_handler(args, model=None):
    llama = None
    if args.backend == "llama":
        from llama_cpp import Llama
        started = time.perf_counter()
        llama = Llama(model_path=args.model_path, n_ctx=args.n_ctx, n_gpu_layers=args.n_gpu_layers,
                      n_batch=args.n_batch, verbose=False)
        print(f"gguf loaded in {time.perf_counter() - started:.1f}s", flush=True)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_args):
            pass

        def _allowed(self):
            hosts = {f"127.0.0.1:{self.server.server_address[1]}",
                     f"localhost:{self.server.server_address[1]}"}
            if self.headers.get("Host") not in hosts:
                return False
            origin = self.headers.get("Origin")
            return not origin or origin in {"http://" + host for host in hosts}

        def _send(self, status, body, mime="application/json"):
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if not self._allowed():
                return self._send(403, b'{"error":"forbidden"}')
            if self.path == "/health":
                if args.backend == "llama":
                    ready = llama is not None
                else:
                    ready = False
                    try:
                        with OPENER.open(args.upstream + "/health", timeout=1) as response:
                            ready = response.status == 200
                    except (HTTPError, URLError, OSError):
                        ready = False
                if not ready:
                    return self._send(503, json.dumps({"model": args.alias, "ready": False}).encode())
                return self._send(200, json.dumps({"model": args.alias, "ready": True}).encode())
            if self.path == "/v1/models":
                return self._send(200, json.dumps({"object": "list", "data": [
                    {"id": args.alias, "object": "model"}]}).encode())
            self._send(404, b'{"error":"not found"}')

        def do_POST(self):
            if not self._allowed():
                return self._send(403, b'{"error":"forbidden"}')
            if self.path != "/v1/chat/completions":
                return self._send(404, b'{"error":"not found"}')
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 262_144:
                return self._send(400, b'{"error":"bad size"}')
            try:
                payload = json.loads(self.rfile.read(length))
            except (ValueError, TypeError):
                return self._send(400, b'{"error":"bad json"}')
            if args.backend == "proxy":
                payload["model"] = args.alias
                request = Request(args.upstream + "/v1/chat/completions",
                                  data=json.dumps(payload, ensure_ascii=False).encode(),
                                  headers={"Content-Type": "application/json"})
                try:
                    with OPENER.open(request, timeout=180) as response:
                        return self._send(response.status, response.read())
                except HTTPError as exc:
                    return self._send(exc.code, exc.read())
                except (URLError, OSError) as exc:
                    return self._send(503, json.dumps({"error": f"upstream unavailable: {exc}"}).encode())
            try:
                result = llama.create_chat_completion(
                    messages=payload.get("messages", []),
                    max_tokens=int(payload.get("max_tokens", 128)),
                    temperature=float(payload.get("temperature", 0.0) or 0.0),
                    stream=False)
            except Exception as exc:  # noqa: BLE001 - surface the real reason
                return self._send(500, json.dumps({"error": str(exc)[:300]}).encode())
            choice = (result.get("choices") or [{}])[0]
            body = {
                "id": "chatcmpl-" + uuid.uuid4().hex[:16],
                "object": "chat.completion",
                "created": int(time.time()),
                "model": args.alias,
                "choices": [{"index": 0,
                             "message": {"role": "assistant",
                                         "content": (choice.get("message") or {}).get("content", "")},
                             "finish_reason": choice.get("finish_reason", "stop")}],
                "usage": result.get("usage", {}),
            }
            self._send(200, json.dumps(body, ensure_ascii=False).encode())

    return Handler


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--backend", choices=("llama", "proxy"), default="proxy")
    parser.add_argument("--model-path", default="")
    parser.add_argument("--upstream", default="http://127.0.0.1:8767")
    parser.add_argument("--alias", default="xiaoman-qwen-preview")
    parser.add_argument("--n-ctx", type=int, default=4096)
    parser.add_argument("--n-gpu-layers", type=int, default=-1)
    parser.add_argument("--n-batch", type=int, default=512)
    args = parser.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(args))
    server.daemon_threads = True
    print(f"serving {args.backend} on {args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    sys.exit(main())
