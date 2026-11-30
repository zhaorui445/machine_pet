"""R36 schedule wording normalization over the prior deterministic calculator."""
try:
    from .state_calculator_r35 import deterministic_reply as _r35_reply
except ImportError:
    from state_calculator_r35 import deterministic_reply as _r35_reply


def deterministic_reply(history, current):
    replacements = (("推迟至", "推迟到"), ("延后至", "延到"),
                    ("提前至", "提前到"), ("调整至", "调整到"), ("改至", "改到"))

    def normalize(text):
        for source, target in replacements:
            text = text.replace(source, target)
        return text

    normalized_history = [(normalize(user), answer) for user, answer in history]
    return _r35_reply(normalized_history, normalize(current))
