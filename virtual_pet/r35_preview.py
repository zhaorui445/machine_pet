"""Isolated R35 development candidate with explicit no-tool operation receipts."""
import re

try:
    from .qwen_preview import MOTION
    from .r34_preview import R34Preview
    from .fact_ledger_r35 import resolve
    from .single_action_r35 import single_action
    from .state_calculator_r35 import deterministic_reply
except ImportError:
    from qwen_preview import MOTION
    from r34_preview import R34Preview
    from fact_ledger_r35 import resolve
    from single_action_r35 import single_action
    from state_calculator_r35 import deterministic_reply

MOTION = "这个预览没有连接移动设备，无法移动或导航。"
_REMINDER_CHANGE = re.compile(r"(?:提醒.{0,16}(?:改|设|调)|(?:改|设置|调整).{0,12}提醒)")
_REMINDER_STATUS = re.compile(r"提醒.{0,16}(?:改好|设好|完成|成功)|(?:改|设置|调整).{0,12}提醒.{0,8}(?:了吗|没有|了没有)")
_NO_REMINDER_TOOL = re.compile(r"没有连接提醒应用|未连接提醒应用|没有接入提醒应用|未接入提醒应用")


class R35Preview(R34Preview):
    name = "小满 R35 开发候选"

    def reply(self, history, user, controller, memories=(), name="小满", style="gentle"):
        if answer := controller._safety(history, user):
            return MOTION if controller.state.motion_state == "safety_stop" else answer
        earlier_users = [old_user for old_user, _answer in history]
        if (_REMINDER_STATUS.search(user)
                and any(_REMINDER_CHANGE.search(old_user) for old_user in earlier_users)
                and any(_NO_REMINDER_TOOL.search(old_user) for old_user in earlier_users)):
            answer = "我没有修改提醒；这个文字版没有连接提醒应用。"
            self.last_audit = {"route": "r35_no_tool_receipt", "reply": answer}
            return answer
        result = resolve(history, user)
        if result.route in {"ratio", "list", "reported_status"} and result.reply:
            self.last_audit = result.export()
            self.last_audit["route"] = f"r35_{result.route}"
            return result.reply
        if answer := single_action(user):
            self.last_audit = {"route": "r35_single_action", "reply": answer}
            return answer
        if answer := deterministic_reply(history, user):
            self.last_audit = {"route": "r35_deterministic", "reply": answer}
            return answer
        return super().reply(history, user, controller, memories, name, style)
