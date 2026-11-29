"""R35 extends known event labels without inferring missing route legs."""
try:
    from .state_calculator_r34 import deterministic_reply as _r34_reply
except ImportError:
    from state_calculator_r34 import deterministic_reply as _r34_reply


def deterministic_reply(history, current):
    normalized_history = [(user.replace("音乐会", "活动").replace("领回", "取回"), answer)
                          for user, answer in history]
    normalized_current = current.replace("音乐会", "活动")
    return _r34_reply(normalized_history, normalized_current)
