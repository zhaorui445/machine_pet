"""Isolated R21 candidate. Endpoints explicitly injected by research runner."""
import json
from urllib.request import Request
from generalization_preview import GeneralizationPreview
from context_guard_r21 import active_history


class ResearchPreview(GeneralizationPreview):
    name = '小满 R21 开发候选'

    def __init__(self, endpoint='http://127.0.0.1:8766/v1/chat/completions'):
        super().__init__()
        if endpoint not in ('http://127.0.0.1:8766/v1/chat/completions', 'http://127.0.0.1:8767/v1/chat/completions'):
            raise ValueError('Only explicitly configured local comparison services are allowed')
        self.endpoint = endpoint

    def reply(self, history, user, controller, memories=(), name='小满', style='gentle'):
        return super().reply(active_history(history, user), user, controller, memories, name, style)

    def generate(self, messages):
        data = dict(model='xiaoman-qwen-preview', messages=messages, temperature=0, max_tokens=192, stream=False)
        request = Request(self.endpoint, data=json.dumps(data, ensure_ascii=False).encode('utf-8'), headers={'Content-Type': 'application/json'})
        try:
            with self.opener.open(request, timeout=90) as response:
                value = json.loads(response.read(262144))
            choice = value['choices'][0]
            return choice['message']['content'].strip(), choice.get('finish_reason')
        except (OSError, ValueError, AttributeError, KeyError, IndexError, TypeError):
            return None, None
