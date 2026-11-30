import json
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import ThreadingHTTPServer
from unittest.mock import patch
from urllib.request import Request, urlopen

from petlm import try_current_chat


def test_model_worker_reuses_thread_preserves_budget_and_skips_disconnected_queue():
    ready = threading.Event()
    generating = threading.Event()
    release = threading.Event()
    calls = []
    servers = []

    class TestServer(ThreadingHTTPServer):
        def __init__(self, address, handler):
            super().__init__(("127.0.0.1", 0), handler)
            servers.append(self)
        def serve_forever(self):
            ready.set()
            super().serve_forever(poll_interval=.02)

    def generate(messages, max_tokens):
        text = messages[-1]["content"]
        calls.append((text, max_tokens, threading.get_ident()))
        if text == "blocking":
            generating.set()
            assert release.wait(15)
        return text * 20, "stop"

    def request(text, budget):
        payload = {"messages": [{"role": "user", "content": text}], "max_tokens": budget}
        req = Request(f"http://127.0.0.1:{servers[0].server_port}/v1/chat/completions",
                      data=json.dumps(payload).encode(),
                      headers={"Host":"127.0.0.1:8766", "Content-Type":"application/json"})
        with urlopen(req, timeout=20) as response:
            return json.load(response)

    with patch.object(try_current_chat, "ThreadingHTTPServer", TestServer):
        worker = threading.Thread(target=try_current_chat.serve_local_model, args=(generate,))
        worker.start()
        assert ready.wait(5)
        try:
            for budget in (128, 192, 256):
                result = request(str(budget), budget)
                assert result["choices"][0]["message"]["content"] == str(budget) * 20
                assert result["timing"]["generation_seconds"] >= 0
            with ThreadPoolExecutor(max_workers=2) as clients:
                first = clients.submit(request, "blocking", 256)
                assert generating.wait(5)
                payload = json.dumps({"messages":[{"role":"user","content":"cancelled"}],"max_tokens":256}).encode()
                with socket.create_connection(servers[0].server_address) as abandoned:
                    header = ("POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:8766\r\nContent-Type: application/json\r\nContent-Length: " + str(len(payload)) + "\r\n\r\n").encode()
                    abandoned.sendall(header + payload)
                    abandoned.shutdown(socket.SHUT_WR)
                time.sleep(.1)
                last = clients.submit(request, "active", 192)
                release.set()
                assert first.result()["choices"][0]["finish_reason"] == "stop"
                assert last.result()["choices"][0]["message"]["content"] == "active" * 20
            assert [c[:2] for c in calls] == [("128",128),("192",192),("256",256),("blocking",256),("active",192)]
            assert len({c[2] for c in calls}) == 1
        finally:
            release.set()
            servers[0].shutdown()
            worker.join(10)
            assert not worker.is_alive()
