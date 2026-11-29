import json
import io
from pathlib import Path
import sys
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock
import pytest

PROJECT = Path(__file__).resolve().parents[1]
APP = PROJECT / "virtual_pet"
sys.path[:0] = [str(APP), str(PROJECT)]
import reply_timing as timing
from app import Pet, Store, Handler
from qwen_preview import QwenPreview
from public_search import PublicSearch, Hit
import local_weather


def records(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_count_time_and_privacy(tmp_path):
    log = tmp_path / "timing.jsonl"
    @timing.timed("generation")
    def generate(messages):
        return "private answer", "stop"
    @timing.timed("network", "public_search")
    def network():
        return "private URL"
    with timing.capture(log, "chat"):
        timing.generate_for("search_keywords", generate, ["private prompt"])
        network()
        timing.generate_for("search_answer", generate, [])
    row = records(log)[0]
    assert row["generation_count"] == 2 and row["network_count"] == 1
    assert row["generation_seconds"] >= 0 and row["network_seconds"] >= 0
    assert abs(row["total_seconds"] - sum(row[k + "_seconds"] for k in ("generation", "network", "other"))) < 0.00001
    assert "private" not in log.read_text()
    assert [e["purpose"] for e in row["events"]] == ["search_keywords", "public_search", "search_answer"]


def test_failure_logged_without_exception_text(tmp_path):
    log = tmp_path / "timing.jsonl"
    @timing.timed("network", "weather")
    def bad():
        raise OSError("secret URL and key")
    with pytest.raises(OSError), timing.capture(log, "weather"):
        bad()
    row = records(log)[0]
    assert row["status"] == "error" and row["network_count"] == 1
    assert row["events"][0]["status"] == "error"
    assert "secret" not in log.read_text()


def test_contexts_are_isolated_between_threads(tmp_path):
    log = tmp_path / "timing.jsonl"
    @timing.timed("generation")
    def generate():
        return "answer", "stop"
    def request(n):
        with timing.capture(log, "chat"):
            for _ in range(n): generate()
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(request, [0, 1, 2, 3]))
    rows = records(log)
    assert sorted(r["generation_count"] for r in rows) == [0, 1, 2, 3]
    assert len({r["id"] for r in rows}) == 4


def test_format_retry_still_checks_and_records_both_attempts(tmp_path):
    model = QwenPreview(review_evidence=True, current_question=True)
    model.generate = timing.timed("generation")(Mock(side_effect=[("第一句。第二句。", "stop"), ("你好呀。", "stop")]))
    pet = Pet(Store(tmp_path / "chat.sqlite"), model_runner=model, verify_receipts=True)
    result = pet.chat("请只用一句话向我问好。")
    row = records(tmp_path / "reply-timings.jsonl")[0]
    assert result["reply"] == "你好呀。"
    assert row["generation_count"] == 2 and row["repair_count"] == 1
    assert row["validation_failures"]
    assert [e["purpose"] for e in row["events"]] == ["dialogue", "repair"]
    assert "第一句" not in str(pet.store.state()["messages"])


def test_model_failure_is_counted(tmp_path):
    model = QwenPreview(current_question=True)
    model.opener = Mock()
    model.opener.open.side_effect = OSError("private request")
    pet = Pet(Store(tmp_path / "chat.sqlite"), model_runner=model, verify_receipts=True)
    result = pet.chat("你好")
    row = records(tmp_path / "reply-timings.jsonl")[0]
    assert row["generation_count"] == 1 and row["events"][0]["status"] == "unavailable"
    assert "暂时没有回复" in result["reply"]


def test_local_tools_and_offline_search_make_no_model_calls(tmp_path):
    model = QwenPreview(current_question=True)
    model.generate = Mock(side_effect=AssertionError("must not generate"))
    pet = Pet(Store(tmp_path / "chat.sqlite"), model_runner=model, verify_receipts=True, web_search=PublicSearch())
    pet.chat("现在几点？")
    pet.chat("上网查一下 GitHub CPython 开源仓库资料")
    rows = records(tmp_path / "reply-timings.jsonl")
    assert len(rows) == 2
    assert all(r["generation_count"] == r["network_count"] == 0 for r in rows)


def test_explicit_github_name_skips_only_discarded_generation(monkeypatch, tmp_path):
    search = PublicSearch()
    search.hits = Mock(return_value=[Hit("python/cpython", "Python source", "https://github.com/python/cpython")])
    generate = Mock(return_value=(json.dumps({"answer": "这是 Python 源码。", "sources": [1]}), "stop"))
    reply = search.reply("上网查一下 GitHub CPython 开源仓库资料", "", "adult", generate)
    assert generate.call_count == 1 and "来源：python/cpython" in reply
    search.hits.assert_called_once_with("github", "CPython")
    assert "search_excerpts" in generate.call_args.args[0][1]["content"]


def test_ambiguous_search_still_generates_keywords():
    search = PublicSearch()
    search.hits = Mock(return_value=[])
    generate = Mock(return_value=("CPython PyPy", "stop"))
    search.reply("上网查一下 GitHub CPython PyPy 开源仓库资料", "", "adult", generate)
    generate.assert_called_once()
    search.hits.assert_called_once_with("github", "CPython PyPy")


@pytest.mark.parametrize("message,style", [
    ("上网查一下 GitHub CPython 我的密码", "adult"),
    ("上网查一下 GitHub CPython 开源仓库资料", "child"),
    ("不要上网搜索 GitHub CPython", "adult"),
])
def test_search_privacy_audience_and_offline_instructions_preserved(message, style):
    search = PublicSearch()
    search.hits = Mock(side_effect=AssertionError("no network"))
    generate = Mock(side_effect=AssertionError("no generation"))
    search.reply(message, "", style, generate)
    generate.assert_not_called()
    search.hits.assert_not_called()


def test_weather_fetch_measured_with_no_city_or_coordinates(tmp_path, monkeypatch):
    client = Mock()
    client.open.return_value = io.BytesIO(b'{"results": []}')
    monkeypatch.setattr(local_weather, "CLIENT", client)
    pet = Pet(Store(tmp_path / "chat.sqlite"), web_search=PublicSearch())
    pet.store.update_settings({"online": True})
    handler = Mock(); handler.server.pet = pet
    with pytest.raises(Exception):
        Handler.action(handler, "/api/weather", {"city": "北京", "when": "今天"})
    row = records(tmp_path / "reply-timings.jsonl")[0]
    assert row["route"] == "weather" and row["network_count"] == 1
    assert row["generation_count"] == 0
    assert "北京" not in json.dumps(row, ensure_ascii=False)


def test_log_failure_does_not_change_completed_reply(tmp_path, monkeypatch):
    monkeypatch.setattr(timing, "append_record", Mock(side_effect=OSError("disk full")))
    pet = Pet(Store(tmp_path / "chat.sqlite"))
    with pytest.warns(RuntimeWarning, match="timing log unavailable"):
        result = pet.chat("现在几点？")
    assert result["reply"] == pet.store.state()["messages"][-1]["content"]


def test_rotation_is_bounded(tmp_path, monkeypatch):
    monkeypatch.setattr(timing, "MAX_LOG_BYTES", 1)
    log = tmp_path / "timing.jsonl"
    for i in range(5): timing.append_record(log, {"index": i})
    assert records(log) == [{"index": 4}]
    assert records(tmp_path / "timing.jsonl.1") == [{"index": 3}]
    assert records(tmp_path / "timing.jsonl.2") == [{"index": 2}]
    assert len(list(tmp_path.iterdir())) == 3


def test_http_reply_correlates_to_durable_timing_record(tmp_path):
    from threading import Thread
    from urllib.request import Request, build_opener, ProxyHandler
    from app import Server
    pet = Pet(Store(tmp_path / "chat.sqlite"))
    server = Server(("127.0.0.1", 0), pet)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        body = json.dumps({"text": "现在几点？"}).encode()
        request = Request(f"http://127.0.0.1:{server.server_port}/api/chat", data=body,
                          headers={"Content-Type": "application/json", "X-Pet-Token": server.token})
        with build_opener(ProxyHandler({})).open(request, timeout=3) as response:
            result = json.load(response)
            assert response.headers["X-Pet-Diagnostics"] == "reply-timing-v1"
        row = records(tmp_path / "reply-timings.jsonl")[0]
        assert result["timing_id"] == row["id"]
        assert row["generation_count"] == row["network_count"] == 0
        assert result["messages"] == pet.store.state()["messages"]
    finally:
        server.shutdown();thread.join();server.server_close()
