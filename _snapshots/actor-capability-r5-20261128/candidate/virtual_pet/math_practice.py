"""Small, verified calculus practice sets for direct exercise requests."""
import re


HIGHER_MATH = re.compile(r"高等数学|高数|微积分")
REQUEST = re.compile(r"(?:给我)?(?:出|来|生成).{0,10}(?:题|练习)|出题|练习题")
SETS = (
    (
        "求极限：\\(\\lim_{x\\to0}\\frac{e^x-1-x}{x^2}\\)。",
        "求导数：\\(y=x^2\\ln x\\)，其中 \\(x>0\\)。",
        "计算定积分：\\(\\int_0^1\\frac{x}{1+x^2}\\,dx\\)。",
    ),
    (
        "求极限：\\(\\lim_{x\\to0}\\frac{\\sin x-x}{x^3}\\)。",
        "求导数：\\(y=\\ln(1+x^2)\\)。",
        "计算定积分：\\(\\int_0^\\pi x\\sin x\\,dx\\)。",
    ),
    (
        "求极限：\\(\\lim_{x\\to\\infty}(\\sqrt{x^2+3x}-x)\\)。",
        "求导数：\\(y=e^x\\cos x\\)。",
        "计算定积分：\\(\\int_0^1 e^{2x}\\,dx\\)。",
    ),
)


def reply(history, user, style="adult"):
    if not HIGHER_MATH.search(user) or not REQUEST.search(user):
        return None
    previous_sets = sum(
        bool(HIGHER_MATH.search(text) and REQUEST.search(text))
        for text, _ in history
    )
    questions = SETS[previous_sets % len(SETS)]
    opening = "来挑战 3 道高数题，先不附答案：" if style == "child" else "给你 3 道高等数学练习题，先不附答案："
    return opening + "\n" + "\n".join(f"{index}. {question}" for index, question in enumerate(questions, 1)) + "\n做完后按题号发来，我可以逐题核对。"
