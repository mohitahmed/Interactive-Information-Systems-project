"""Tests for v2: emotion model export/loading, feature mapping and the conversation loop.

py-feat, Furhat and Gemini are faked, so no robot, camera, API key or face models are needed.
Run from the repo root:  python v2/tests/test_bartender.py
"""
import json
import os
import sys
import tempfile
import types as pytypes

import numpy as np
import pandas as pd

V2 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, V2)
sys.path.insert(0, os.path.join(V2, "model_training"))
os.environ["GEMINI_API_KEY"] = "test-key"

import bartender as b  # noqa: E402
import train  # noqa: E402
from emotions import AU_COLUMNS, EMOTIONS, GESTURES  # noqa: E402

failures = []


def check(name, cond):
    print(("PASS " if cond else "FAIL ") + name)
    if not cond:
        failures.append(name)


# --- synthetic training data with the real column layout ---
rng = np.random.default_rng(0)
rows = []
for person in range(12):
    for k, emotion in enumerate(EMOTIONS):
        for angle in ["S", "HL", "HR"]:
            r = {"person": f"P{person}", "emotion": emotion, "angle": angle}
            for i, au in enumerate(AU_COLUMNS):
                r[f"au_{au}"] = float(np.clip(rng.normal(0.3 + 0.5 * (i % 7 == k), 0.15), 0, 1))
                r[f"svm_{au}"] = float(r[f"au_{au}"] > 0.5)
            p = rng.dirichlet(np.ones(7))
            p[k] += 1
            for j, e in enumerate(EMOTIONS):
                r[f"emo_{e}"] = p[j] / p.sum()
            rows.append(r)
df = pd.DataFrame(rows)
tmp = tempfile.mkdtemp()

# 1. exported logistic regression == sklearn's own predictions
name = "logistic regression on continuous AUs + py-feat emotions"
features = train.FEATURE_SETS["continuous AUs + py-feat emotions"]
train.export(name, df, tmp)
model = b.EmotionModel(os.path.join(tmp, "emotion_model.json"))
sk = train.make_logreg().fit(df[features].to_numpy(float), df["emotion"].map(EMOTIONS.index))
X = df[features].to_numpy(float)
check("logreg export matches sklearn probabilities",
      np.allclose(model.predict_proba(X), sk.predict_proba(X), atol=1e-8))

# 2. exported XGBoost == xgboost's own predictions
train.export("XGBoost on continuous AUs + py-feat emotions", df, tmp)
model = b.EmotionModel(os.path.join(tmp, "emotion_model.json"))
xg = train.make_xgb().fit(X, df["emotion"].map(EMOTIONS.index))
check("xgboost export matches xgboost probabilities",
      np.allclose(model.predict_proba(X), xg.predict_proba(X), atol=1e-6))
check("xgboost probabilities sum to 1", np.allclose(model.predict_proba(X).sum(axis=1), 1))

# 3. py-feat argmax "model"
train.export("py-feat", df, tmp)
model = b.EmotionModel(os.path.join(tmp, "emotion_model.json"))
emo = df[train.FEATURE_SETS["py-feat emotions"]].to_numpy(float)
check("py-feat argmax export picks py-feat's top emotion",
      (model.predict_proba(emo).argmax(axis=1) == emo.argmax(axis=1)).all())

# 4. wrong class list is rejected
spec = json.load(open(os.path.join(tmp, "emotion_model.json")))
spec["classes"] = ["happy", "sad"]
bad = os.path.join(tmp, "bad.json")
json.dump(spec, open(bad, "w"))
try:
    b.EmotionModel(bad)
    check("mismatched classes rejected", False)
except ValueError:
    check("mismatched classes rejected", True)


# --- emotion detector with a fake py-feat ---
class FakeFex(pd.DataFrame):
    @property
    def aus(self):
        return self[[c for c in self.columns if c.startswith("AU")]]

    @property
    def emotions(self):
        return self[list(b.PYFEAT_EMOTIONS)]


class FakeDetector:
    def __init__(self):
        self.result = None

    def detect_image(self, path):
        assert os.path.exists(path)
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


def fake_fex(faces, boxes):
    """faces: list of (aus dict, py-feat emotion dict)."""
    rows = []
    for (aus, emotions), (w, h) in zip(faces, boxes):
        r = {au: aus.get(au, 0.1) for au in AU_COLUMNS}
        r.update({k: emotions.get(k, 0.0) for k in b.PYFEAT_EMOTIONS})
        r.update(FaceRectWidth=w, FaceRectHeight=h)
        rows.append(r)
    return FakeFex(pd.DataFrame(rows))


train.export("logistic regression on continuous AUs + py-feat emotions", df, tmp)
det = FakeDetector()
ed = b.EmotionDetector(os.path.join(tmp, "emotion_model.json"), detector=det)
frame = np.zeros((48, 48, 3), dtype=np.uint8)

det.result = fake_fex([({"AU12": 0.9}, {"fear": 1.0}), ({"AU04": 0.7}, {"happiness": 1.0})], [(10, 10), (90, 90)])
vec = ed.features(frame)
check("features: largest face, AUs in order",
      vec[AU_COLUMNS.index("AU04")] == 0.7 and vec[AU_COLUMNS.index("AU12")] == 0.1)
check("features: py-feat emotion names mapped (happiness -> emo_happy)",
      vec[20 + EMOTIONS.index("happy")] == 1.0 and vec[20 + EMOTIONS.index("afraid")] == 0.0)

# column order from py-feat must not matter
shuffled = det.result[list(reversed(det.result.columns))]
det.result = FakeFex(shuffled)
check("features: independent of py-feat column order", np.array_equal(ed.features(frame), vec))

det.result = fake_fex([({}, {})], [(np.nan, np.nan)])
det.result.loc[0, AU_COLUMNS] = np.nan
check("no face -> neutral", ed.predict([frame]) == "neutral")
det.result = RuntimeError("boom")
check("detector error -> neutral", ed.predict([frame, frame]) == "neutral")

# a strongly 'sad' face according to the training pattern is predicted sad
k = EMOTIONS.index("sad")
aus = {au: (0.8 if i % 7 == k else 0.3) for i, au in enumerate(AU_COLUMNS)}
det.result = fake_fex([(aus, {"sadness": 0.9, "neutral": 0.1})], [(100, 100)])
check("clear sad face -> sad", ed.predict([frame, frame, frame]) == "sad")

# --- gestures and prompt cover all 7 moods ---
check("a gesture for every mood", sorted(GESTURES) == EMOTIONS)
check("prompt mentions every mood", all(e in b.SYSTEM_PROMPT for e in EMOTIONS))


# --- conversation loop with fake robot + fake Gemini ---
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


moods = iter(["surprised", "afraid", "disgusted"])
bot = b.FurhatBartender.__new__(b.FurhatBartender)
bot.furhat = FakeFurhat(["", "whoa, free drinks?", "is that a spider", "bye"])
bot.chat = FakeChat(["Yes, tonight only!", RuntimeError("API down"), "Take care! [end]"])
bot.emotions = pytypes.SimpleNamespace(predict=lambda frames: next(moods))
bot.webcam = FakeCam()
bot.frames_per_turn = 3
bot.run()

said = [t for t, _ in bot.furhat.said]
check("greets first, all speech blocking", said[0] == b.GREETING and all(bl for _, bl in bot.furhat.said))
check("prompt carries the new moods", bot.chat.prompts[0] == "(surprised) whoa, free drinks?")
check("API failure -> fallback", said[2] == b.FALLBACK_REPLY)
check("[end] stripped and ends loop", said[-1] == "Take care!" and len(said) == 4)
check("gestures for new moods", bot.furhat.gestures[1:] == ["Surprise", "Nod", "BrowFrown"])

print("\nALL PASSED" if not failures else f"\n{len(failures)} FAILED: {failures}")
sys.exit(1 if failures else 0)
