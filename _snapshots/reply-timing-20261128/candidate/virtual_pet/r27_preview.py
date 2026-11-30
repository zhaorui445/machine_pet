"""Isolated R27 candidate for development comparison only."""
from generalization_preview import GeneralizationPreview
from qwen_preview import MOTION
from fact_ledger_r27 import active_turns, resolve
from state_calculator_r27 import deterministic_reply


class R27Preview(GeneralizationPreview):
    name = "小满 R27 开发候选"

    def reply(self, history, user, controller, memories=(), name="小满", style="gentle"):
        if answer := controller._safety(history, user):
            return MOTION if controller.state.motion_state == "safety_stop" else answer
        self.last_audit = resolve(history, user).export()
        if self.last_audit["route"] != "model":
            return self.last_audit["reply"] or "缺少必要信息，无法可靠确定。"
        if answer := deterministic_reply(history, user):
            self.last_audit["route"] = "r27_calculator"
            self.last_audit["reply"] = answer
            return answer
        self._ledger_note = (
            "\n只依据用户原话逐轮更新对象、数值、单位、时间、负责人和状态来源。"
            "更正只替换明确指出的项目，其余保留。每个数字必须核对单位及所属对象。"
            "只计算已知区间；中途点之后的路程未知时，不得断言赶得上。"
            "旧报告只代表报告时点；没有新报告时，当前状态未知，不得说仍在旧状态。"
            "缺少替换库存、包含关系或关键路段时只问一个必要问题，不猜。"
            "回答用户最后一问，遵守最新格式，控制在一到三句，不复述整段过程。"
        )
        active = {index for index, _ in active_turns(history, user)}
        recent = [(text, answer) for index, (text, answer) in enumerate(history) if index in active]
        return super().reply(recent, user, controller, memories, name, style)

    def generate(self, messages):
        if messages and messages[0].get("role") == "system":
            note = self._ledger_note
            if not messages[0]["content"].endswith(note):
                messages[0]["content"] += note
        return super().generate(messages)
