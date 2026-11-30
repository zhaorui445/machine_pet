"""Open 小满 in a Windows app window and start its local services on demand."""
import json
import msvcrt
import os
from pathlib import Path
import queue
import re
import socket
import subprocess
import sys
import threading
import time
import tkinter as tk
from tkinter import ttk
from urllib.error import HTTPError
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

ROOT = Path(__file__).resolve().parents[1]
CANDIDATE = "--candidate" in sys.argv[1:]
CANDIDATE_ROOT = ROOT / "_snapshots/actor-capability-r5-20261128/candidate/virtual_pet"
APP_ROOT = CANDIDATE_ROOT if CANDIDATE else ROOT / "virtual_pet"
DATA = (CANDIDATE_ROOT / "data/petlm/previews/topic-followup-r6" if CANDIDATE
        else ROOT / "data/petlm/previews/xiaoman-audience-r1")
RUNTIME = DATA / "desktop"
PYTHON = ROOT / ".venv/Scripts/python.exe"
WEB_PORT = 8770 if CANDIDATE else 8768
MODEL_PORT = 8766
WEB = f"http://127.0.0.1:{WEB_PORT}"
MODEL = f"http://127.0.0.1:{MODEL_PORT}"
CHAT_URL = WEB + "/?desktop=1"


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *_args, **_kwargs):
        return None


CLIENT = build_opener(ProxyHandler({}), NoRedirect())


def port_open(port):
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.5):
            return True
    except OSError:
        return False


def model_ready():
    try:
        with CLIENT.open(MODEL + "/health", timeout=1) as response:
            status = json.load(response)
        return status == {"model": "xiaoman-qwen-preview", "ready": True}
    except HTTPError as exc:
        if exc.code != 501:
            return False
    except (ValueError, OSError):
        return False

    # The previous preview predates /health. Check that it can actually
    # reply before sharing it with the desktop window.
    request = Request(MODEL + "/v1/chat/completions", headers={"Content-Type": "application/json"},
                      data=json.dumps({"model": "xiaoman-qwen-preview", "messages": [
                          {"role": "user", "content": "只回复两个字：就绪"}
                      ]}, ensure_ascii=False).encode("utf-8"))
    try:
        with CLIENT.open(request, timeout=30) as response:
            result = json.load(response)["choices"][0]
        return bool(result["message"]["content"]) and result["finish_reason"] == "stop"
    except (KeyError, IndexError, TypeError, ValueError, OSError):
        return False


def web_ready():
    try:
        with CLIENT.open(CHAT_URL, timeout=2) as response:
            page = response.read(64_000).decode("utf-8")
        match = re.search(r'name="pet-token" content="([A-Za-z0-9_-]{32,})"', page)
        if not match or 'id="audience-dialog"' not in page:
            return False
        request = Request(WEB + "/api/state", headers={"X-Pet-Token": match[1]})
        with CLIENT.open(request, timeout=2) as response:
            state = json.load(response)
        model = state["model"]
        return model["mode"] == "qwen" and model["audience_modes"] is True and type(state["settings"]["online"]) is bool
    except (KeyError, TypeError, ValueError, OSError):
        return False


def start_service(name, args, port, ready, timeout):
    if port_open(port):
        if ready():
            return
        raise RuntimeError(f"{name}端口已占用，请关闭占用该端口的程序后重试。")

    log = RUNTIME / f"{name}.log"
    with log.open("wb") as stream:
        env = os.environ.copy()
        if CANDIDATE:
            env["PYTHONPATH"] = str(ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        process = subprocess.Popen(
            [str(PYTHON), "-X", "utf8", *args],
            cwd=ROOT, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW, env=env,
        )
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"{name}启动失败。\n日志：{log}")
        if ready():
            return
        # Readiness endpoints are local and cheap. Poll more frequently so the
        # window opens immediately after each service becomes ready, without
        # changing the model load or health-check behavior.
        time.sleep(0.25)
    raise RuntimeError(f"{name}准备时间较长。可稍后双击小满重试。\n日志：{log}")


def open_window():
    programs = [os.environ.get(key) for key in ("ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA")]
    for folder in programs:
        if not folder:
            continue
        for app in ("Microsoft/Edge/Application/msedge.exe", "Google/Chrome/Application/chrome.exe"):
            browser = Path(folder) / app
            if browser.is_file():
                subprocess.Popen([str(browser), "--app=" + CHAT_URL], cwd=ROOT)
                return
    raise RuntimeError("找不到 Microsoft Edge 或 Google Chrome，无法打开小满窗口。")


def launch(update, show_window=True, window_opened=lambda: None):
    RUNTIME.mkdir(parents=True, exist_ok=True)
    if not PYTHON.is_file():
        raise RuntimeError(f"找不到项目的 Python 环境。\n{PYTHON}")
    with (RUNTIME / "start.lock").open("a+b") as lock:
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            raise RuntimeError("小满正在启动，请查看已经打开的启动窗口。") from exc
        update("正在准备改进候选版…" if CANDIDATE else "正在准备聊天窗口和本地模型…")
        model_done = threading.Event()
        model_errors = []

        def prepare_model():
            try:
                start_service("模型", ["-m", "petlm.try_current_chat", "serve"], MODEL_PORT, model_ready, 720)
            except Exception as exc:
                model_errors.append(exc)
            finally:
                model_done.set()

        # The lightweight UI can start while model files are being verified and
        # loaded. The app independently checks readiness before model requests.
        threading.Thread(target=prepare_model, daemon=True).start()
        app_script = str(CANDIDATE_ROOT / "app.py") if CANDIDATE else "virtual_pet/app.py"
        start_service("聊天", [
            app_script, "--port", str(WEB_PORT), "--data-dir", str(DATA),
            "--qwen-receipt-preview", "--status-candidate", "--writing-candidate", "--source-candidate",
            "--grounded-writing", "--practical-followup", "--care-advice", "--care-revision", "--care-contract",
            "--causal-sentence", "--current-question", "--web-search",
        ], WEB_PORT, web_ready, 30)
        if show_window:
            open_window()
            window_opened()
        update("改进候选版已准备好。" if CANDIDATE else "聊天窗口已准备好，本地模型仍在加载时可先使用时钟和计时。")
        model_done.wait()
        if model_errors:
            raise model_errors[0]


def main():
    if "--check" in sys.argv[1:]:
        launch(print, show_window=False)
        return

    window = tk.Tk()
    window.title("小满（改进候选）" if CANDIDATE else "小满")
    window.resizable(False, False)
    panel = ttk.Frame(window, padding=24)
    panel.pack(fill="both", expand=True)
    status = tk.StringVar(value="正在启动小满…")
    ttk.Label(panel, textvariable=status, wraplength=380, justify="left").pack(anchor="w")
    progress = ttk.Progressbar(panel, mode="indeterminate", length=340)
    progress.pack(fill="x", pady=(14, 0))
    progress.start(12)
    events = queue.Queue()

    def task():
        try:
            launch(lambda message: events.put(("status", message)),
                   window_opened=lambda: events.put(("opened", "")))
            events.put(("ready", ""))
        except (RuntimeError, OSError) as exc:
            events.put(("error", str(exc)))

    def poll():
        while not events.empty():
            event, message = events.get_nowait()
            if event == "ready":
                window.destroy()
                return
            if event == "opened":
                window.withdraw()
                continue
            status.set(message)
            if event == "error":
                window.deiconify()
                progress.destroy()
                ttk.Button(panel, text="关闭", command=window.destroy).pack(anchor="e", pady=(16, 0))
                return
        window.after(100, poll)

    threading.Thread(target=task, daemon=True).start()
    window.after(100, poll)
    window.mainloop()


if __name__ == "__main__":
    main()
