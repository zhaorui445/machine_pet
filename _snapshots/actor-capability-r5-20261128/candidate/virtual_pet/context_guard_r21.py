"""R21 isolated context candidate: keep risk on neutral follow-up statements."""
import re
from context_guard import ContextController, context_state, safety_reply, TOPIC, UNRELATED

RESOLVED = re.compile(r"已(?:经)?(?:交给|交到|归还)|已经离开|不再接触")


def active_history(history, user):
    """Explicit topic boundaries separate normal generation as well as safety."""
    if TOPIC.search(user):
        return []
    start = 0
    for index, (text, _) in enumerate(history):
        if TOPIC.search(text):
            start = index
    return history[start:]


class R21Controller(ContextController):
    def _safety(self, history, user):
        relevant = active_history(history, user)
        risk, _ = context_state(relevant, user)
        if risk is not None and not RESOLVED.search(user) and not UNRELATED.search(user):
            # Keep the risk even for a bare supplement such as mentioning a
            # nearby tool. Do not require the user to repeat a name or pronoun.
            return safety_reply(relevant, user + '。下一步怎么办？')
        return super()._safety(relevant, user)
