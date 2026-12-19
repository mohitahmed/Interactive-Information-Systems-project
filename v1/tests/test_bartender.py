"""Tests for bartender.py with py-feat, Furhat and Gemini faked out. Run: python tests/test_bartender.py"""
import os
import sys
import types as pytypes

import numpy as np
import pandas as pd

V1 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, V1)

# --- fake py-feat so the tests run without downloading its face models ---
feat = pytypes.ModuleType("feat")
feat_detector = pytypes.ModuleType("feat.detector")


class FakeFex(pd.DataFrame):
    @property
    def aus(self):
        return self[[c for c in self.columns if c.startswith("AU")]]


class FakeDetector:
    def __init__(self, **kw):
        self.next_result = None
        self.calls = 0

    def detect_image(self, path):
        assert os.path.exists(path), "frame should be written to disk"
        self.calls += 1
        r = self.next_result
        if isinstance(r, Exception):
            raise r
        return r


feat_detector.Detector = FakeDetector
sys.modules["feat"] = feat
sys.modules["feat.detector"] = feat_detector
os.environ["GEMINI_API_KEY"] = "test-key"

import bartender as b  # noqa: E402

AU = b.AU_COLUMNS


def fex(rows, boxes):
    df = pd.DataFrame(rows, columns=AU)
    df["FaceRectWidth"] = [w for w, h in boxes]
    df["FaceRectHeight"] = [h for w, h in boxes]
    return FakeFex(df)


frame = np.zeros((48, 48, 3), dtype=np.uint8)
failures = []


def check(name, cond):
    print(("PASS " if cond else "FAIL ") + name)
    if not cond:
        failures.append(name)


# 1. thresholds unchanged from the original
check("happy", b.classify_valence_arousal(0.5, 0.5) == "happy")
check("angry", b.classify_valence_arousal(-0.5, 0.5) == "angry")
check("sad", b.classify_valence_arousal(-0.5, -0.5) == "sad")
check("neutral", b.classify_valence_arousal(0.05, 0.9) == "neutral")

# 2. emotion detector on the real model
det = FakeDetector()
ed = b.EmotionDetector(detector=det)
small = np.zeros(20)
big = np.zeros(20); big[AU.index("AU12")] = 1; big[AU.index("AU06")] = 1  # smile
det.next_result = fex([small, big], [(10, 10), (100, 100)])
check("picks largest face", np.array_equal(ed.action_units(frame), big))
det.next_result = fex([[np.nan] * 20], [(np.nan, np.nan)])
check("no face -> None", ed.action_units(frame) is None)
check("no face -> neutral", ed.predict([frame]) == "neutral")
det.next_result = RuntimeError("boom")
check("detector error -> neutral", ed.predict([frame, frame]) == "neutral")

det.next_result = fex([big], [(100, 100)])
expected = ed.model.inplace_predict(big.reshape(1, -1))[0]
label = ed.predict([frame, frame, frame])
check(f"prediction matches model ({label}, va={expected})",
      label == b.classify_valence_arousal(*expected) and det.calls >= 3)

# regression check: the notebook (training section, last cell) recorded this prediction from the original model
recorded = np.zeros(20)
for au in ("AU04", "AU23", "AU28"):
    recorded[AU.index(au)] = 1
check("model reproduces notebook prediction",
      np.allclose(ed.model.inplace_predict(recorded.reshape(1, -1))[0], [-0.21781695, -0.00164882], atol=1e-6))

# column order: shuffled columns from py-feat must be reordered
shuffled = fex([big], [(100, 100)])
shuffled = FakeFex(shuffled[list(reversed(AU)) + ["FaceRectWidth", "FaceRectHeight"]])
det.next_result = shuffled
check("AU columns reordered", np.array_equal(ed.action_units(frame), big))

# 3. webcam frame selection
cam = b.Webcam()
for i in range(20):
    cam._frames.append((float(i), np.full((2, 2, 3), i, np.uint8)))
got = cam.frames_since(10.0, 3)
check("frames_since spreads over the period", [int(f[0, 0, 0]) for f in got] == [10, 14, 19])
check("frames_since falls back to latest", int(cam.frames_since(99.0, 3)[0][0, 0, 0]) == 19)
check("frames_since empty buffer", b.Webcam().frames_since(0.0, 3) == [])


# 4. full conversation loop with fake robot + fake Gemini
class FakeFurhat:
    def __init__(self, heard):
        self.heard = list(heard)
        self.said, self.gestures = [], []

    def say(self, text, blocking=False):
        self.said.append((text, blocking))

    def gesture(self, name):
        self.gestures.append(name)

    def listen(self):
        return pytypes.SimpleNamespace(message=self.heard.pop(0))


class FakeChat:
    def __init__(self, replies):
        self.replies, self.prompts = list(replies), []

    def send_message(self, prompt):
        self.prompts.append(prompt)
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return pytypes.SimpleNamespace(text=r)


class FakeCam:
    def start(self): pass
    def wait_until_ready(self, timeout=10.0): return True
    def frames_since(self, since, n): return [frame]
    def stop(self): self.stopped = True


bot = b.FurhatBartender.__new__(b.FurhatBartender)
bot.furhat = FakeFurhat(["", "I just got promoted!", "my day was bad", "bye"])
bot.chat = FakeChat(["Congrats, drinks on me!", RuntimeError("API down"), "Take care! [end]"])
bot.emotions = pytypes.SimpleNamespace(predict=lambda frames: "happy")
bot.webcam = FakeCam()
bot.frames_per_turn = 3
bot.run()

said = [t for t, _ in bot.furhat.said]
check("greets first", said[0] == b.GREETING)
check("all speech blocking", all(bl for _, bl in bot.furhat.said))
check("empty listen skipped", bot.chat.prompts[0] == "(happy) I just got promoted!")
check("API failure -> fallback, keeps going", said[2] == b.FALLBACK_REPLY)
check("[end] (any case) stripped and ends loop", said[-1] == "Take care!" and len(said) == 4)
check("gesture from emotion", bot.furhat.gestures[1:] == ["BigSmile"] * 3)
check("webcam stopped", getattr(bot.webcam, "stopped", False))

print("\nALL PASSED" if not failures else f"\n{len(failures)} FAILED: {failures}")
sys.exit(1 if failures else 0)
