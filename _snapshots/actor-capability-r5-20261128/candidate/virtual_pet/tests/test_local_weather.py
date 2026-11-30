from unittest.mock import patch

import local_weather


def test_fallback_searches_chinese_city_with_city_suffix():
    place = {
        "name": "廊坊市", "country": "中国", "country_code": "CN",
        "admin1": "河北省", "feature_code": "PPLA2", "latitude": 39.52, "longitude": 116.71,
    }
    forecast = {
        "daily": {
            "time": ["2026-11-29", "2026-11-30", "2026-12-01"],
            "temperature_2m_min": [1, 2, 3], "temperature_2m_max": [8, 9, 10],
            "weather_code": [0, 1, 2], "precipitation_probability_max": [0, 10, 20],
        },
    }
    with patch("local_weather.fetch", side_effect=[{"results": []}, {"results": [place]}, forecast]) as fetch:
        reply, available = local_weather.forecast("廊坊", "今天")

    assert available is True
    assert "廊坊市" in reply
    assert fetch.call_args_list[0].args[1]["name"] == "廊坊"
    assert fetch.call_args_list[1].args[1]["name"] == "廊坊市"


def test_city_suffix_is_not_removed_from_user_query():
    with patch("local_weather.fetch", return_value={"results": []}) as fetch:
        reply, available = local_weather.forecast("廊坊市", "今天")

    assert available is False
    assert "没找到「廊坊市」" in reply
    assert fetch.call_args_list[0].args[1]["name"] == "廊坊市"


def test_forecast_timeout_is_reported_after_city_was_recognized():
    place = {
        "name": "廊坊市", "country": "中国", "country_code": "CN",
        "admin1": "河北省", "feature_code": "PPLA2", "latitude": 39.52, "longitude": 116.71,
    }
    with patch("local_weather.fetch", side_effect=[{"results": [place]}, TimeoutError]):
        reply, available = local_weather.forecast("廊坊", "今天")

    assert available is False
    assert "已识别「廊坊」" in reply
    assert "天气预报服务暂时无响应" in reply
