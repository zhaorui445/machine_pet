"""Isolated R31 development candidate; never wired into the production baseline."""
try:
    from .qwen_preview import MOTION
    from .r28_preview import R28Preview
    from .fact_ledger_r31 import resolve
    from .single_action_r31 import single_action
except ImportError:
    from qwen_preview import MOTION
    from r28_preview import R28Preview
    from fact_ledger_r31 import resolve
    from single_action_r31 import single_action

MOTION = "这个预览没有连接移动设备，无法移动或导航。"


class R31Preview(R28Preview):
    name = "小满 R31 开发候选"

    def reply(self, history, user, controller, memories=(), name="小满", style="gentle"):
        if answer := controller._safety(history, user):
            return MOTION if controller.state.motion_state == "safety_stop" else answer
        result = resolve(history, user)
        if result.route == "ratio" and result.reply:
            self.last_audit = result.export()
            self.last_audit["route"] = "r31_ratio"
            return result.reply
        if answer := single_action(user):
            self.last_audit = {"route": "r31_single_action", "reply": answer}
            return answer
        return super().reply(history, user, controller, memories, name, style)
