"""Isolated R34 development candidate; not connected to production routing."""
try:
    from .qwen_preview import MOTION
    from .r33_preview import R33Preview
    from .fact_ledger_r34 import resolve
    from .state_calculator_r34 import deterministic_reply
except ImportError:
    from qwen_preview import MOTION
    from r33_preview import R33Preview
    from fact_ledger_r34 import resolve
    from state_calculator_r34 import deterministic_reply

MOTION = "这个预览没有连接移动设备，无法移动或导航。"


class R34Preview(R33Preview):
    name = "小满 R34 开发候选"

    def reply(self, history, user, controller, memories=(), name="小满", style="gentle"):
        if answer := controller._safety(history, user):
            return MOTION if controller.state.motion_state == "safety_stop" else answer
        result = resolve(history, user)
        if result.route == "ratio" and result.reply:
            self.last_audit = result.export()
            self.last_audit["route"] = "r34_ratio"
            return result.reply
        if answer := deterministic_reply(history, user):
            self.last_audit = {"route": "r34_deterministic", "reply": answer}
            return answer
        return super().reply(history, user, controller, memories, name, style)
