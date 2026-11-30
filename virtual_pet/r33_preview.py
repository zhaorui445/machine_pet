"""Isolated R33 development candidate with source-backed latest-status replies."""
try:
    from .qwen_preview import MOTION
    from .r32_preview import R32Preview
    from .fact_ledger_r33 import resolve
except ImportError:
    from qwen_preview import MOTION
    from r32_preview import R32Preview
    from fact_ledger_r33 import resolve

MOTION = "这个预览没有连接移动设备，无法移动或导航。"


class R33Preview(R32Preview):
    name = "小满 R33 开发候选"

    def reply(self, history, user, controller, memories=(), name="小满", style="gentle"):
        if answer := controller._safety(history, user):
            return MOTION if controller.state.motion_state == "safety_stop" else answer
        result = resolve(history, user)
        if result.route == "reported_status" and result.reply:
            self.last_audit = result.export()
            self.last_audit["route"] = "r33_reported_status"
            return result.reply
        return super().reply(history, user, controller, memories, name, style)
