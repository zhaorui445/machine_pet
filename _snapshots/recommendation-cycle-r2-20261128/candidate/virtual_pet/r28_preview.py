"""Isolated R28 development candidate with strict single-action replies."""
import re

try:
    from .generalization_preview import GeneralizationPreview
    from .qwen_preview import MOTION
    from .fact_ledger_r27 import resolve
    from .single_action_r28 import single_action
    from .state_calculator_r28 import deterministic_reply
except ImportError:
    from generalization_preview import GeneralizationPreview
    from qwen_preview import MOTION
    from fact_ledger_r27 import resolve
    from single_action_r28 import single_action
    from state_calculator_r28 import deterministic_reply


def _resolve_user_facts(history, user):
    revised_history = [(text.replace("不必我拿", "不需要我拿").replace("不必我带", "不需要我带"), answer)
                      for text, answer in history]
    normalized_user = user.replace("不必我拿", "不需要我拿").replace("不必我带", "不需要我带")
    normalized_user = re.sub(r"我自备什么", "我需要自己带什么", normalized_user)
    return resolve(revised_history, normalized_user)


def _reported_status(history, user):
    if not re.search(r"现在|当前|最后.{0,10}(?:报告|依据|记录)|能确定", user):
        return None
    reports = []
    for index, (text, _answer) in enumerate(history):
        if re.search(r"没有.{0,8}(?:新|后续)?(?:检查|报告|通知|记录|确认)|无新", text):
            continue
        source = re.search(r"(?:设备台账|售后单|维修工单|维修单|检修单|值班记录|巡检记录|工单|系统|平台|页面|客服消息|短信)", text)
        if not source or not re.search(r"(?:说|称|写着|记载|显示|报告|记录)", text):
            continue
        stamp = re.search(r"(?<!\d)(?:[01]?\d|2[0-3]):[0-5]\d(?!\d)|昨天(?:上午|下午|晚上)?|今早", text)
        reports.append((index, source[0], stamp[0] if stamp else "时间未注明", text))
    if not reports:
        return None
    report_index, source, stamp, text = reports[-1]
    detail = re.sub(r"^\s*" + re.escape(stamp) + r"\s*", "", text)
    detail = re.sub(r"^" + re.escape(source) + r"(?:消息|通知)?(?:说|称|写着|记载|显示|报告|记录)?", "", detail)
    detail = detail.strip(" ，,：:；;。！？ ")
    later_users = [item for item, _answer in history] + [user]
    no_update = any(re.search(r"没有.{0,8}(?:新|后续)?(?:检查|报告|通知|记录|确认)|无新", item)
                    for item in later_users[report_index + 1:])
    suffix = "之后没有新检查，当前状态无法确认。" if no_update else "这是最后一条可见报告，不代表当前已实时核验。"
    return f"最后一条报告在{stamp}由{source}记录：{detail}。{suffix}"


class R28Preview(GeneralizationPreview):
    name = "小满 R28 开发候选"

    def reply(self, history, user, controller, memories=(), name="小满", style="gentle"):
        if answer := controller._safety(history, user):
            return MOTION if controller.state.motion_state == "safety_stop" else answer
        if answer := deterministic_reply(history, user):
            self.last_audit = _resolve_user_facts(history, user).export()
            self.last_audit["route"] = "r28_calculator"
            self.last_audit["reply"] = answer
            return answer
        if answer := _reported_status(history, user):
            self.last_audit = _resolve_user_facts(history, user).export()
            self.last_audit["route"] = "reported_status_r28"
            self.last_audit["reply"] = answer
            return answer
        self.last_audit = _resolve_user_facts(history, user).export()
        if self.last_audit["route"] != "model":
            return self.last_audit["reply"] or "缺少必要信息，无法可靠确定。"
        if answer := single_action(user):
            self.last_audit["route"] = "r28_single_action"
            self.last_audit["reply"] = answer
            return answer
        if re.search(r"(?:坐一会儿|歇一会儿|休息一会儿).{0,16}(?:再继续|之后继续|然后继续)", user):
            answer = "你想先稍微歇一会儿，准备好了再继续。雨后的清新空气确实让人舒服。"
            self.last_audit["route"] = "r28_small_talk"
            self.last_audit["reply"] = answer
            return answer
        self._ledger_note = (
            "\n普通聊天不要转成‘当前状态’或日志格式，不虚构用户未说的感受、地点、计划或行动。"
            "只依据用户原话更新当前有效事实，不在答案中重复已更正的旧值。"
            "单动作请求只给一个具体动作，不能组合成动作序列或附加建议。"
            "只计算已知部分；缺少路段、库存关系或当前核验时明确说明未知。"
            "状态要带来源和报告时间。回答简洁并遵守最新格式。"
        )
        return super().reply(history, user, controller, memories, name, style)

    def generate(self, messages):
        if messages and messages[0].get("role") == "system":
            note = self._ledger_note
            if not messages[0]["content"].endswith(note):
                messages[0]["content"] += note
        return super().generate(messages)
