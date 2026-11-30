"""R26 isolated candidate; uses source-backed facts and deterministic calculations."""
from generalization_preview import GeneralizationPreview
from qwen_preview import MOTION
from state_calculator_r26 import deterministic_reply
from fact_ledger_r26 import active_turns, resolve


class R26Preview(GeneralizationPreview):
    name = "小满 R26 统一事实账本开发候选"

    def reply(self, history, user, controller, memories=(), name="小满", style="gentle"):
        if answer := controller._safety(history, user):
            return MOTION if controller.state.motion_state == "safety_stop" else answer
        self.last_audit = resolve(history, user).export()
        if self.last_audit["route"] != "model":
            return self.last_audit["reply"] or "缺少必要信息，无法可靠确定。"
        if answer := deterministic_reply(history, user):
            self.last_audit["route"] = "r26_calculator"
            self.last_audit["reply"] = answer
            return answer
        self._ledger_note = (
            "\n事实使用要求：核对用户明确给出的对象、时间、数值、单位、负责人和排除项；"
            "事实只从用户原话提取，不能把旧助手回答当依据。缺少关键字段时明确说明未知。"
            "不要主动计算用户没有问的数字；外部状态须说明报告来源和时间，不能把旧报告说成实时核验。"
        )
        active = {index for index, _text in active_turns(history, user)}
        recent_history = [(text, answer) for index, (text, answer) in enumerate(history) if index in active]
        return super().reply(recent_history, user, controller, memories, name, style)

    def generate(self, messages):
        if messages and messages[0].get("role") == "system":
            note = self._ledger_note
            if not messages[0]["content"].endswith(note):
                messages[0]["content"] += note
        return super().generate(messages)
