from unittest.mock import Mock, patch
from xml.etree import ElementTree

from public_search import Hit, PublicSearch


def test_unknown_public_question_uses_general_search_without_an_api_key():
    search = PublicSearch()
    search.rss = Mock(return_value=[Hit("官方发布说明", "页面说明了发布事项。", "https://example.org/release")])
    generate = Mock(side_effect=[("Qwen release", "stop"), ('{"answer":"页面说明了发布事项。","sources":[1]}', "stop")])

    answer = search.reply("Qwen 是什么时候发布的？", "这方面我不太清楚。", "adult", generate)

    assert "页面说明了发布事项" in answer
    assert "https://example.org/release" in answer
    assert search.rss.call_args.args == ("Qwen release", "adult")


def test_child_search_requests_strict_safe_search():
    search = PublicSearch()
    response = b"""<rss><channel><item><title>Example</title><link>https://example.org/a</link><description>Public result.</description></item></channel></rss>"""

    with patch.object(search.client, "open") as opened:
        opened.return_value.__enter__.return_value.read.return_value = response
        hits = list(search.rss("public science", "child"))

    assert hits == [Hit("Example", "Public result.", "https://example.org/a")]
    request = opened.call_args.args[0]
    assert "adlt=strict" in request.full_url


def test_offline_no_search_instruction_and_sensitive_queries_never_search():
    search = PublicSearch()
    search.rss = Mock()

    assert search.reply("不要上网搜索：某公开问题是什么？", "我不知道。", "adult", Mock()) is None
    assert search.reply("如何破解账号？", "我不知道。", "adult", Mock()) is None
    assert search.rss.call_count == 0


def test_search_is_not_triggered_for_non_question_local_uncertainty():
    search = PublicSearch()
    search.rss = Mock()

    assert search.reply("我晚饭吃什么？", "我不确定。", "adult", Mock()) is None
    assert search.rss.call_count == 0


def test_rss_parser_uses_structured_xml_and_ignores_non_https_or_search_host_results():
    search = PublicSearch()
    response = b"""<rss><channel>
      <item><title>Valid &amp; useful</title><link>https://example.org/page</link><description>Use &amp; verify this.</description></item>
      <item><title>HTTP result</title><link>http://example.org/page</link><description>Not TLS.</description></item>
      <item><title>Search host</title><link>https://www.bing.com/search?q=x</link><description>Not a source.</description></item>
    </channel></rss>"""
    with patch.object(search.client, "open") as opened:
        opened.return_value.__enter__.return_value.read.return_value = response
        hits = list(search.rss("sample", "adult"))

    assert hits == [Hit("Valid & useful", "Use & verify this.", "https://example.org/page")]
