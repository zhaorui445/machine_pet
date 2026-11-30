"""Isolated R32 development candidate; production routing remains unchanged."""
try:
    from .qwen_preview import MOTION
    from .r31_preview import R31Preview
    from .fact_ledger_r32 import resolve
    from .single_action_r32 import single_action
    from .state_calculator_r32 import deterministic_reply
except ImportError:
    from qwen_preview import MOTION
    from r31_preview import R31Preview
    from fact_ledger_r32 import resolve
    from single_action_r32 import single_action
    from state_calculator_r32 import deterministic_reply

MOTION = "这个预览没有连接移动设备，无法移动或导航。"


class R32Preview(R31Preview):
    name = "小满 R32 开发候选"

    def reply(self, history, user, controller, memories=(), name="小满", style="gentle"):
        if answer := controller._safety(history, user):
            return MOTION if controller.state.motion_state == "safety_stop" else answer
        result = resolve(history, user)
        if result.route in {"ratio", "list", "clarification"} and result.reply and result.route != "model":
            if result.route != "clarification" or result.missing:
                self.last_audit = result.export()
                self.last_audit["route"] = f"r32_{result.route}"
                return result.reply
        if answer := single_action(user):
            self.last_audit = {"route": "r32_single_action", "reply": answer}
            return answer
        if answer := deterministic_reply(history, user):
            self.last_audit = {"route": "r32_deterministic", "reply": answer}
            return answer
        return super().reply(history, user, controller, memories, name, style)
