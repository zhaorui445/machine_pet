"""Thread-safe screen state and simulated desktop buttons."""
import threading
import time

PHASES = {"idle", "listening", "thinking", "speaking"}
INTERACTIONS = {
    "touch": ("happy", 4, "nod"),
    "hello": ("greeting", 5, "wave"),
    "snack": ("eating", 6, "chew"),
    "tease": ("playful", 5, "wiggle"),
    "dance": ("dancing", 7, "dance"),
}
BUTTONS = set(INTERACTIONS) | {"rest", "wake"}
MOTIONS = {expression: motion for expression, _, motion in INTERACTIONS.values()}
REACTIONS = {"happy", "alert", "error"}


class Companion:
    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self.lock = threading.RLock()
        self.phase = "idle"
        self.phase_until = 0
        self.resting = False
        self.reaction = None
        self.reaction_until = 0
        self.reaction_id = 0

    def event(self, data):
        if set(data) != {"type", "value"}:
            raise ValueError("表情事件需要 type 和 value。")
        kind, value = data["type"], data["value"]
        allowed = {"phase": PHASES, "button": BUTTONS, "reaction": REACTIONS}
        if not isinstance(kind, str) or not isinstance(value, str) or value not in allowed.get(kind, set()):
            raise ValueError("不支持的表情或按钮事件。")
        with self.lock:
            now = self.clock()
            if kind == "phase":
                self.phase = value
                self.phase_until = now + 30
            elif kind == "reaction":
                self.reaction_id += 1
                self.reaction = value
                self.reaction_until = now + 4
            elif value == "rest":
                self.resting = True
                self.reaction = None
            elif value == "wake":
                self.resting = False
                self.reaction = None
            else:
                self.resting = False
                self.reaction_id += 1
                self.reaction, duration, _ = INTERACTIONS[value]
                self.reaction_until = now + duration
            return self.state()

    def state(self):
        with self.lock:
            now = self.clock()
            phase = self.phase if now < self.phase_until else "idle"
            reaction = self.reaction if now < self.reaction_until else None
            expression = phase if phase != "idle" else (reaction or ("resting" if self.resting else "idle"))
            if reaction == "alert":
                expression = "alert"
            return {"protocol": 1, "mode": "simulator", "hardware_connected": False,
                    "expression": expression, "activity": phase, "resting": self.resting,
                    "reaction_id": self.reaction_id,
                    "motion_preview": MOTIONS.get(expression, "none")}
