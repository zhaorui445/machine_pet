import importlib.machinery
import importlib.util
import io
import json
from pathlib import Path
import sqlite3
import sys
import threading
from unittest.mock import Mock
import pytest

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "virtual_pet"))
sys.path.insert(1, str(PROJECT))
import app
import qwen_preview


def test_committed_messages_include_checked_reply_and_stable_ids(tmp_path):
    model = Mock(ready=True, source="qwen", audience_modes=True)
    model.reply.return_value = "今天过得怎么样？"
    pet = app.Pet(app.Store(tmp_path / "chat.sqlite"), model_runner=model, verify_receipts=True)
    result = pet.chat("你好")
    assert result["messages"] == pet.store.state()["messages"]
    assert [r["role"] for r in result["messages"]] == ["user", "assistant"]
    assert result["messages"][-1]["content"] == result["reply"]
    assert all(type(r["id"]) is int for r in result["messages"])
    model.reply.return_value = "我已经帮你发送了邮件。"
    result = pet.chat("聊聊明天的安排。")
    assert result["receipt"]["status"] == "not_executed"
    assert "我已经帮你发送了邮件" not in str(result["messages"])


def test_loading_does_not_call_model_or_write_fake_chat(tmp_path):
    model = Mock(ready=False)
    pet = app.Pet(app.Store(tmp_path / "chat.sqlite"), model_runner=model)
    assert pet.state()["model"]["ready"] is False
    with pytest.raises(app.UserError, match="正在加载"):
        pet.chat("帮我写一个故事")
    model.reply.assert_not_called()
    assert pet.store.state()["messages"] == []
    assert "reply" in pet.chat("现在几点？")
    result = pet.chat("记住：我喜欢绿色")
    assert result["receipt"]["status"] == "success"
    assert len(pet.store.state()["memories"]) == 1


def test_failed_logging_and_replay_do_not_return_new_message_snapshot(tmp_path, monkeypatch):
    store = app.Store(tmp_path / "chat.sqlite")
    pet = app.Pet(store)
    result = pet.chat("记住：我喜欢绿色", ("request-one", "same"))
    assert result["logged"] is True
    result = pet.chat("记住：我喜欢绿色", ("request-one", "same"))
    assert result["logged"] is False and "messages" not in result
    def failed(*args):
        raise sqlite3.OperationalError("disk write failed")
    monkeypatch.setattr(store, "exchange", failed)
    result = pet.chat("记住：我喜欢蓝色")
    assert result["receipt"]["status"] == "success"
    assert result["logged"] is False and "messages" not in result


def test_readiness_is_cached_and_never_generates(monkeypatch):
    preview = qwen_preview.QwenPreview(monitor_readiness=True)
    preview.opener = Mock()
    preview.opener.open.return_value = io.BytesIO(b'{"model":"xiaoman-qwen-preview","ready":true}')
    assert preview.ready is True and preview.ready is True
    preview.opener.open.assert_called_once_with("http://127.0.0.1:8766/health", timeout=0.4)
    preview._health_checked = float("-inf")
    preview.opener.open.side_effect = OSError("offline")
    assert preview.ready is False


def desktop(tmp_path, monkeypatch):
    loader = importlib.machinery.SourceFileLoader("desktop_speed", str(PROJECT / "virtual_pet/desktop.pyw"))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    monkeypatch.setattr(module, "RUNTIME", tmp_path)
    monkeypatch.setattr(module, "PYTHON", Path(sys.executable))
    return module


def test_window_opens_before_model_loading_finishes(tmp_path, monkeypatch):
    module = desktop(tmp_path, monkeypatch)
    loading = threading.Event()
    window = threading.Event()
    def service(name, *args):
        if name == "模型":
            loading.set()
            assert window.wait(2), "UI must open before model finishes"
        else:
            assert loading.wait(2)
    monkeypatch.setattr(module, "start_service", service)
    monkeypatch.setattr(module, "open_window", window.set)
    module.launch(lambda *_: None)
    assert window.is_set()


def test_model_failure_is_reported_after_window_open(tmp_path, monkeypatch):
    module = desktop(tmp_path, monkeypatch)
    def service(name, *args):
        if name == "模型":
            raise RuntimeError("model failed")
    monkeypatch.setattr(module, "start_service", service)
    monkeypatch.setattr(module, "open_window", lambda: None)
    with pytest.raises(RuntimeError, match="model failed"):
        module.launch(lambda *_: None)


def test_existing_services_are_reused(tmp_path, monkeypatch):
    module = desktop(tmp_path, monkeypatch)
    monkeypatch.setattr(module, "port_open", lambda port: True)
    popen = Mock()
    monkeypatch.setattr(module.subprocess, "Popen", popen)
    module.start_service("test", [], 8766, lambda: True, 2)
    popen.assert_not_called()


def test_verified_cache_rejects_corruption_missing_files_and_source_change(tmp_path):
    from petlm import inference_cache
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "config.json").write_text(json.dumps({"quantization_config": {
        "quant_method": "bitsandbytes", "bnb_4bit_quant_type": "nf4",
        "bnb_4bit_use_double_quant": True, "load_in_4bit": True}}))
    (cache / "tokenizer_config.json").write_text("{}")
    (cache / "model.safetensors").write_bytes(b"test fixture only")
    files = {p.name: inference_cache.sha(p) for p in cache.iterdir()}
    manifest = {"schema": 1, "source": {"base_source": "fixed"}, "files": files}
    (cache / "cache-manifest.json").write_text(json.dumps(manifest))
    assert inference_cache.validate_cache(cache, manifest["source"]) == manifest
    with pytest.raises(ValueError, match="source changed"):
        inference_cache.validate_cache(cache, {"base_source": "changed"})
    (cache / "model.safetensors").write_bytes(b"damaged")
    with pytest.raises(ValueError, match="integrity failure"):
        inference_cache.validate_cache(cache, manifest["source"])
    (cache / "model.safetensors").unlink()
    with pytest.raises(ValueError, match="Incomplete"):
        inference_cache.validate_cache(cache, manifest["source"])


def test_incomplete_cache_build_never_becomes_active(tmp_path):
    from petlm import inference_cache
    model = Mock(peft_config=None)
    model.save_pretrained.side_effect = OSError("disk full")
    cache = tmp_path / "cache"
    with pytest.raises(OSError, match="disk full"):
        inference_cache.write_cache(model, Mock(), cache, {})
    assert not cache.exists()


def test_in_process_preview_does_not_depend_on_running_http_service():
    preview = qwen_preview.QwenPreview()
    preview.opener = Mock()
    assert preview.ready is True
    preview.opener.open.assert_not_called()


def test_safety_route_still_runs_while_model_is_loading(tmp_path):
    controller = Mock()
    controller._safety.return_value = "请先远离危险区域。"
    controller.state.motion_state = "idle"
    model = Mock(ready=False, source="qwen", audience_modes=True)
    pet = app.Pet(app.Store(tmp_path / "chat.sqlite"), model_runner=model,
                  verify_receipts=True, controller_factory=lambda: controller)
    result = pet.chat("这里出现了危险。")
    assert result["reply"] == "请先远离危险区域。"
    model.reply.assert_not_called()
