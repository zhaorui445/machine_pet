"""City forecasts from Open-Meteo. Network requests use only a city or coordinates."""
from datetime import date
import json
import math
import re
from reply_timing import timed
from urllib.parse import urlencode
from urllib.request import Request, build_opener

from clock_tools import PREFIX
from public_search import NoRedirect


DAY = re.compile(r"现在|实时|当前|今天|今日|明天|后天|未来三天|未来3天|近三天|近3天")
CITY = re.compile(r"(?:[\u3400-\u9fff]{2,24}|[A-Za-z][A-Za-z .'-]{1,40})")
PRIVATE = re.compile(r"我家|我们|我的|住址|门牌|小区|附近|这[儿里]|那[儿里]|当前位置|当地|手机|学校|酒店|单位|公司|[省市县区镇街路]号")
FORECAST_QUERY = "要查哪个城市的天气？"
CODES = {
    0: "晴", 1: "大部晴", 2: "多云", 3: "阴",
    45: "雾", 48: "冻雾", 51: "小毛毛雨", 53: "毛毛雨", 55: "较强毛毛雨",
    56: "轻微冻毛毛雨", 57: "冻毛毛雨", 61: "小雨", 63: "中雨", 65: "大雨",
    66: "轻微冻雨", 67: "冻雨", 71: "小雪", 73: "中雪", 75: "大雪", 77: "雪粒",
    80: "小阵雨", 81: "阵雨", 82: "强阵雨", 85: "小阵雪", 86: "强阵雪",
    95: "雷阵雨", 96: "雷阵雨伴冰雹", 99: "强雷阵雨伴冰雹",
}
CLIENT = build_opener(NoRedirect())


def weather_intent(message):
    text = PREFIX.sub("", message).strip().rstrip("？?。！!")
    match = re.fullmatch(
        r"(?:上网|联网)?(?:帮我)?(?:查(?:看|询|一下|下|查)?|告诉我|看看)?\s*[:：]?\s*"
        r"([^。！？\n：:]{0,60}?)(?:的)?(?:天气(?:预报)?|气温|会下雨吗|会下雪吗)"
        r"(?:是怎么样|怎么样|如何|是多少|多少度|是多少度|几度|预报|会下雨吗|吗|呢)?",
        text, re.I)
    if not match:
        return None
    city = match[1]
    day = DAY.search(city)
    when = day[0] if day else "今天"
    if day:
        city = city[:day.start()] + city[day.end():]
    return city.strip(), when


def valid_city(text):
    return bool(CITY.fullmatch(text) and not PRIVATE.search(text)
                and not re.search(r"请|帮|查|问|所以|因为|为什么|如果|哪个|什么|解释|好不好|怎么玩|不知道|明天|后天", text))


@timed('network', 'weather')
def fetch(url, params):
    request = Request(url + "?" + urlencode(params), headers={
        "Accept": "application/json", "User-Agent": "XiaomanLocalPet/1.0",
    })
    with CLIENT.open(request, timeout=8) as response:
        raw = response.read(65537)
    if len(raw) > 65536:
        raise ValueError("Weather response too large")
    return json.loads(raw)


def number(value, low, high):
    if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
        raise ValueError("Invalid weather value")
    return value


def forecast(city, when):
    stage = "geocoding"
    try:
        names = [city]
        if (re.search(r"[\u3400-\u9fff]", city) and not city.endswith(("市", "县", "区", "旗", "州", "盟", "地区"))):
            names.append(city + "市")
        places = []
        for name in names:
            places = fetch("https://geocoding-api.open-meteo.com/v1/search", {
                "name": name, "count": 8, "language": "zh", "format": "json",
            }).get("results", [])
            if places:
                break
        if not places:
            return f"没找到「{city}」，请试试城市的标准名称。", False
        place = places[0]
        exact_names = {city.casefold().removesuffix("市"), str(place["name"]).casefold().removesuffix("市")}
        if 2 <= len(city) <= 24 and re.search(r"[\u3400-\u9fff]", city):
            comparable = [item for item in places if item.get("country_code") == "CN"
                          and str(item.get("name", "")).removesuffix("市") in exact_names
                          and item.get("feature_code", "").startswith("PPL")]
            if comparable:
                place = comparable[0]
        lat = number(place["latitude"], -90, 90)
        lon = number(place["longitude"], -180, 180)
        stage = "forecast"
        data = fetch("https://api.open-meteo.com/v1/forecast", {
            "latitude": lat, "longitude": lon, "timezone": "auto", "forecast_days": 3,
            "current": "temperature_2m,weather_code",
            "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max",
        })
        location = " · ".join(dict.fromkeys(str(place[key]) for key in ("country", "admin1", "name")
                                            if place.get(key)))
        if not location or len(location) > 120 or "\n" in location:
            raise ValueError("Invalid weather location")
        if when in {"现在", "实时", "当前"}:
            current = data["current"]
            temperature = number(current["temperature_2m"], -130, 90)
            description = CODES.get(current["weather_code"], "天气状况暂无")
            moment = current["time"]
            if not re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}", moment):
                raise ValueError("Invalid forecast timestamp")
            body = f"{location} · 当地时间 {moment.replace('T', ' ')}\n{description}，{temperature:g}℃。"
        else:
            indexes = range(3) if when in {"未来三天", "未来3天", "近三天", "近3天"} else ({"明天": 1, "后天": 2}.get(when, 0),)
            daily = data["daily"]
            lines = [f"{location} · 当地天气预报"]
            for index in indexes:
                day = date.fromisoformat(daily["time"][index]).isoformat()
                temp_min = number(daily["temperature_2m_min"][index], -130, 90)
                temp_max = number(daily["temperature_2m_max"][index], temp_min, 90)
                description = CODES.get(daily["weather_code"][index], "天气状况暂无")
                probability = daily["precipitation_probability_max"][index]
                rain = "降水概率暂无" if probability is None else f"最高降水概率 {number(probability, 0, 100):g}%"
                lines.append(f"{day}　{description}，{temp_min:g}～{temp_max:g}℃，{rain}")
            body = "\n".join(lines)
        return body + "\n来源：Open-Meteo｜https://open-meteo.com/", True
    except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError):
        if stage == "forecast":
            return f"已识别「{city}」，但天气预报服务暂时无响应，请稍后再试。", False
        return "城市查询服务暂时不可用，请稍后再试。", False
