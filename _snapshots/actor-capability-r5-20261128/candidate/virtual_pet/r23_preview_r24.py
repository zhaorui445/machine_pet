"""R24 isolated candidate with an evidence ledger and fail-closed structured updates."""
import json
from generalization_preview import GeneralizationPreview
from qwen_preview import MOTION
from state_calculator import deterministic_reply
from state_ledger_r24 import build_ledger, structured_reply


class R24Preview(GeneralizationPreview):
    name = "小满 R24 事实账本候选"

    def reply(self, history, user, controller, memories=(), name="小满", style="gentle"):
        if answer := controller._safety(history, user):
            return MOTION if controller.state.motion_state == "safety_stop" else answer
        if answer := structured_reply(history, user):
            return answer
        if answer := deterministic_reply(history, user):
            return answer
        facts = build_ledger(history, user)
        self._ledger_note = (
            "\n事实核对规则：以下原文只来自用户，先前助手回答不是事实来源。"
            "只计算或复述用户当前要求的内容，不主动补算未询问的数值。"
            "数字、时间、单位和安排分别更新；明确未改的项目保持原值。"
            "外部状态需带上最后报告的来源/时间；没有新证据时不能说已实时确认。"
            "缺少判断所需条件时明确说无法判断，不能用剩余时间直接推断能否赶上。"
            "\n用户事实账本：" + json.dumps([fact.source for fact in facts[-8:]], ensure_ascii=False)
        )
        return super().reply(history, user, controller, memories, name, style)

    def generate(self, messages):
        if messages and messages[0].get('role') == 'system':
            messages[0]['content'] += self._ledger_note
        return super().generate(messages)
