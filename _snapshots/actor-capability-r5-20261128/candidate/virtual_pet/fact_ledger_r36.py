"""R36 parsing fixes for serving updates and source-specific status reports."""
import re

try:
    from .fact_ledger_r25 import Fact, active_turns
    from .fact_ledger_r26 import R26LedgerResult
    from .fact_ledger_r35 import resolve as _resolve_r35
except ImportError:
    from fact_ledger_r25 import Fact, active_turns
    from fact_ledger_r26 import R26LedgerResult
    from fact_ledger_r35 import resolve as _resolve_r35


_STATUS_ASK = re.compile(
    r"(?:现在|当前|此刻|目前).{0,20}(?:状态|确认|确定|稳定|正常|完成|通过|到达|到站|修好|恢复)|"
    r"(?:能否|能不能|可以).{0,18}(?:确认|确定).{0,10}(?:状态|稳定|正常|完成|通过|到达|到站)"
)
_SOURCE = re.compile(
    r"物流专员|客服专员|承运方|维护人员|维修人员|现场人员|物业人员|技师|"
    r"楼宇系统|门禁系统|物业系统|设备台账|维修工单|客服工单|维修记录|服务平台|"
    r"快递页面|物流短信|校务平台|客服消息|系统|平台|工单|页面|短信|记录"
)
_SIGNAL = re.compile(r"显示|提示|写着|记载|记录|报告|通知|称|说|测试|试机|扫描|交由|恢复|成功|失败|异常|正常")
_NO_FOLLOWUP = re.compile(r"(?:没有|尚未|未|没再).{0,12}(?:复测|复查|再测|核验|检查|更新|扫描|通知|报告)")


def _latest_report(history, user):
    turns = active_turns(history, user)
    reports = []
    for turn, text in turns:
        source = _SOURCE.search(text)
        if not source or not _SIGNAL.search(text):
            continue
        stamp = re.search(r"(?<!\d)(?:[01]?\d|2[0-3]):[0-5]\d(?!\d)|昨晚|今早|今晨|今日", text)
        reports.append((turn, source[0], stamp[0] if stamp else "未注明时间", text))
    if not reports:
        return None
    turn, source, stamp, text = reports[-1]
    later = next((candidate for later_turn, candidate in turns
                  if later_turn > turn and _NO_FOLLOWUP.search(candidate)), None)
    result = R26LedgerResult(route="reported_status")
    result.record(Fact("转述状态", None, text, owner=source, user_text=text, turn=turn, time=stamp),
                  "latest_report")
    if later:
        result.reply = (f"最后一条可见报告（{stamp}，来源：{source}）：{text.strip('。')}。"
                        f"随后提到“{later.strip('。')}”，因此当前状态无法确认。")
        result.missing.append("当前状态的最新复核")
    else:
        result.reply = (f"最后一条可见报告（{stamp}，来源：{source}）：{text.strip('。')}。"
                        "这不等于当前已实时核验。")
        result.missing.append("当前状态的最新核验")
    result.audit.append({"action": "latest_report_selected", "basis": "latest chronological user report"})
    return result


def resolve(history, user):
    if _STATUS_ASK.search(user):
        result = _latest_report(history, user)
        if result:
            return result

    originals = {}

    def normalize(text):
        normalized = re.sub(r"(本轮|这一轮)(?=\s*(?:改)?\s*(?:按|按照))", "本次", text)
        if normalized != text:
            originals[normalized] = text
        return normalized

    normalized_history = [(normalize(old_user), answer) for old_user, answer in history]
    normalized_user = normalize(user)
    result = _resolve_r35(normalized_history, normalized_user)
    for fact in result.facts:
        if fact.user_text in originals:
            fact.user_text = originals[fact.user_text]
    for entry in result.audit:
        if entry.get("user_text") in originals:
            entry["user_text"] = originals[entry["user_text"]]
    return result
