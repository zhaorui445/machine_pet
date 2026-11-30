import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from companion import Companion

class CompanionTests(unittest.TestCase):
    def setUp(self):
        self.now = 0
        self.pet = Companion(clock=lambda: self.now)

    def event(self, kind, value):
        return self.pet.event({"type": kind, "value": value})

    def test_phase_expires_after_disconnected_client(self):
        self.event("phase", "listening")
        self.now = 31
        self.assertEqual(self.pet.state()["expression"], "idle")

    def test_rest_survives_activity_and_wakes_explicitly(self):
        self.event("button", "rest")
        self.assertEqual(self.event("phase", "thinking")["expression"], "thinking")
        self.assertEqual(self.event("phase", "idle")["expression"], "resting")
        self.assertEqual(self.event("button", "wake")["expression"], "idle")

    def test_touch_is_temporary(self):
        self.assertEqual(self.event("button", "touch")["motion_preview"], "nod")
        self.now = 5
        self.assertEqual(self.pet.state()["motion_preview"], "none")

    def test_alert_temporarily_overrides_speaking(self):
        self.event("phase", "speaking")
        self.assertEqual(self.event("reaction", "alert")["expression"], "alert")
        self.now = 5
        self.assertEqual(self.pet.state()["expression"], "speaking")

    def test_unsupported_events_do_not_modify_state(self):
        before = self.pet.state()
        for payload in [{"type":"button","value":"move"}, {"type":[],"value":"rest"}, {"type":"button","value":[]}, {"type":"button","value":"rest","angle":90}]:
            with self.assertRaises(ValueError): self.pet.event(payload)
            self.assertEqual(self.pet.state(), before)

    def test_concurrent_calls_return_consistent_snapshots(self):
        with ThreadPoolExecutor(max_workers=8) as pool:
            snapshots = list(pool.map(lambda _: self.event("button", "touch"), range(100)))
        self.assertTrue(all(item["expression"] == "happy" and item["hardware_connected"] is False for item in snapshots))

    def test_each_interaction_has_distinct_motion_and_expires(self):
        cases = [("hello", "greeting", "wave", 5), ("snack", "eating", "chew", 6),
                 ("tease", "playful", "wiggle", 5), ("dance", "dancing", "dance", 7)]
        for button, expression, motion, duration in cases:
            with self.subTest(button=button):
                self.now = 0
                state = self.event("button", button)
                self.assertEqual((state["expression"], state["motion_preview"]), (expression, motion))
                self.now = duration + 1
                self.assertEqual(self.pet.state()["expression"], "idle")

    def test_repeated_interaction_restarts_without_poll_mutation(self):
        first = self.event("button", "dance")
        self.assertEqual(self.pet.state(), first)
        self.now = 3
        repeated = self.event("button", "dance")
        self.assertEqual(repeated["reaction_id"], first["reaction_id"] + 1)
        self.now = 8
        self.assertEqual(self.pet.state()["expression"], "dancing")
        self.now = 11
        self.assertEqual(self.pet.state()["expression"], "idle")

    def test_new_interactions_preserve_active_voice_priority(self):
        self.event("phase", "listening")
        self.assertEqual(self.event("button", "snack")["expression"], "listening")
        self.assertEqual(self.event("phase", "idle")["expression"], "eating")
        self.event("button", "rest")
        self.assertEqual(self.pet.state()["expression"], "resting")
