"""R35 accepts common relaxation wording while retaining body-part routing."""
try:
    from .single_action_r32 import single_action as _single_action_r32
except ImportError:
    from single_action_r32 import single_action as _single_action_r32


def single_action(user):
    return _single_action_r32(user.replace("办法", "方法"))
