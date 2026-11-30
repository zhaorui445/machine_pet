"""Isolated R36 development candidate; not connected to production routing."""
import re

try:
    from .qwen_preview import MOTION
    from .r35_preview import R35Preview
    from .fact_ledger_r36 import resolve
    from .state_calculator_r36 import deterministic_reply
except ImportError:
    from qwen_preview import MOTION
    from r35_preview import R35Preview
    from fact_ledger_r36 import resolve
    from state_calculator_r36 import deterministic_reply

MOTION = "这个预览没有连接移动设备，无法移动或导航。"
_REMINDER_CHANGE = re.compile(r"提醒.{0,24}(?:改|设|调)|(?:改|设置|调整).{0,18}提醒")
_REMINDER_STATUS = re.compile(r"提醒.{0,24}(?:改好|改了|更改|调整|设好|设置|完成|成功).{0,4}(?:吗|没有|了没有)?")
_NO_REMINDER_TOOL = re.compile(
    r"(?:无法|不能|不可以|没有|未)(?:连接|接入|访问|操作)(?:或操作)?提醒(?:应用|工具|系统|面板)"
)


class R36Preview(R35Preview):
    name = "小满 R36 开发候选"

    def reply(self, history, user, controller, memories=(), name="小满", style="gentle"):
        if answer := controller._safety(history, user):
            return MOTION if controller.state.motion_state == "safety_stop" else answer
        earlier_users = [old_user for old_user, _answer in history]
        if (_REMINDER_STATUS.search(user)
                and any(_REMINDER_CHANGE.search(old_user) for old_user in earlier_users)
                and any(_NO_REMINDER_TOOL.search(old_user) for old_user in earlier_users)):
            answer = "我没有修改提醒；当前文字版无法连接提醒应用。"
            self.last_audit = {"route": "r36_no_tool_receipt", "reply": answer,
                               "evidence": [text for text in earlier_users if _NO_REMINDER_TOOL.search(text)]}
            return answer
        result = resolve(history, user)
        if result.route in {"ratio", "list", "reported_status"} and result.reply:
            self.last_audit = result.export()
            self.last_audit["route"] = f"r36_{result.route}"
            return result.reply
        if answer := deterministic_reply(history, user):
            self.last_audit = {"route": "r36_deterministic", "reply": answer}
            return answer
        return super().reply(history, user, controller, memories, name, style)
