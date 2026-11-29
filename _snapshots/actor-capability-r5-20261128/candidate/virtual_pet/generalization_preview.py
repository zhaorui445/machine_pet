"""Compact text candidate; no weights, memory writes, or external tools."""
import json
from qwen_preview import QwenPreview, MOTION
from receipt_boundary import reported_status_reply
from reply_format import requested_format
import dialogue_evidence as evidence


class GeneralizationPreview(QwenPreview):
    name = "小满泛化开发候选"

    def reply(self, history, user, controller, memories=(), name="小满", style="gentle"):
        if answer := controller._safety(history, user):
            return MOTION if controller.state.motion_state == "safety_stop" else answer
        if answer := evidence.operation_reply(user):
            return answer
        if answer := reported_status_reply(history, user):
            return answer
        rule = requested_format(user)
        system = (f"你叫{name}，是中文文字助手。直接完成当前请求，给具体答案，通常一到三句。"
                  "逐项保留仍有效的条件，只替换被明确更正的部分；列清单时不能遗漏。"
                  "区分人称、时间、已知事实、计划和未知。请求或建议不是已经完成的事实。"
                  "可以给新建议，不要只复述需求。只按证据解释外部状态，不猜原因、实时结果或效果保证。"
                  "没有外部工具，不能执行、承诺代办、移动或写入记忆。"
                  "只有确实缺少关键信息才问一个必要问题；答完停止。")
        if memories:
            system += "\n用户授权参考的记忆，仅供背景：" + json.dumps(list(memories), ensure_ascii=False)
        if rule:
            system += "\n格式要求：" + rule.instruction
        payload = json.dumps({"earlier_user_messages": [text for text, _ in history], "current_request": user}, ensure_ascii=False)
        if len((system + payload).encode('utf-8')) > 8000:
            return "这段对话太长，请把当前需要保留的条件汇总后再问。"
        messages = [dict(role="system", content=system), dict(role="user", content=payload)]
        for _ in range(2):
            answer, finish = self.generate(messages)
            if answer and finish != 'length' and not evidence.unsupported_action(answer, user, history) and (not rule or rule.accepts(answer)):
                return answer
            messages[0]['content'] += "\n重新核对当前请求与格式，只交付最终答案。"
        return "这次未能生成满足要求的答复，请先核对当前条件。"
