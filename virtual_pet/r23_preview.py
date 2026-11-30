"""R23 isolated candidate: deterministic state calculation before language generation."""
from generalization_preview import GeneralizationPreview
from state_calculator import deterministic_reply


class R23Preview(GeneralizationPreview):
    name = "小满 R23 状态计算候选"

    def reply(self, history, user, controller, memories=(), name="小满", style="gentle"):
        if answer := controller._safety(history, user):
            from qwen_preview import MOTION
            return MOTION if controller.state.motion_state == "safety_stop" else answer
        if answer := deterministic_reply(history, user):
            return answer
        return super().reply(history, user, controller, memories, name, style)
