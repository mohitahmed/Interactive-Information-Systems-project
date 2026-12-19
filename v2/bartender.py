"""The Pourfect Bartender v2: a Furhat bartender that adapts to the customer's mood.

Pipeline per turn:
    webcam frames while the customer speaks
    -> py-feat: continuous action units + emotion probabilities for the largest face
    -> emotion model (trained on KDEF, see model_training/) gives probabilities for 7 moods
    -> probabilities averaged over the frames -> most likely mood
    -> Furhat gesture + mood-tagged prompt to Gemini
"""

import json
import os
import re
import tempfile
import threading
import time
from collections import deque

import cv2
import numpy as np
from dotenv import load_dotenv

from emotions import AU_COLUMNS, EMOTIONS, GESTURES

load_dotenv()

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL_PATH = os.path.join(HERE, "emotion_model.json")
DEFAULT_GEMINI_MODEL = "gemini-flash-latest"

# py-feat emotion column -> our mood name
PYFEAT_EMOTIONS = {
    "anger": "angry",
    "disgust": "disgusted",
    "fear": "afraid",
    "happiness": "happy",
    "sadness": "sad",
    "surprise": "surprised",
    "neutral": "neutral",
}

SYSTEM_PROMPT = (
    "You are a friendly bartender. Each prompt is from a customer. "
    "Before the prompt, in brackets, is the customer's mood as read from their face, for example:\n\n"
    "\"(sad) This day sucks.\"\n\n"
    "The mood is one of: happy, neutral, sad, angry, afraid, surprised, disgusted. "
    "Respond as a bartender and adapt to the mood:\n"
    "- happy: match their good mood.\n"
    "- neutral: be friendly and welcoming.\n"
    "- sad: be sympathetic and try to lift their mood.\n"
    "- angry: stay calm and help them cool down.\n"
    "- afraid: be reassuring.\n"
    "- surprised: be curious and play along.\n"
    "- disgusted: ask what's wrong and offer something else.\n"
    "The mood comes from a camera and can be wrong, so if their words clearly say otherwise, go by their words. "
    "Your response will be short, maximum 2 lines. "
    "If the customer says goodbye, farewell, or similar, respond with a goodbye message and add '[END]' "
    "at the end of your response."
)

GREETING = "Hello, I'm your bartender today. How can I help you?"
FALLBACK_REPLY = "Sorry, I didn't quite catch that. Could you say it again?"
END_TAG = re.compile(r"\[\s*END\s*\]", re.IGNORECASE)


class Webcam:
    """Owns the camera on a background thread and keeps a short history of frames.

    Only this thread touches cv2.VideoCapture, so frames can be read safely from the
    conversation loop. Press 'q' in the preview window to hide it (capture continues).
    """

    def __init__(self, index=0, show_preview=True, buffer_seconds=10.0, sample_interval=0.25):
        self.index = index
        self.show_preview = show_preview
        self.buffer_seconds = buffer_seconds
        self.sample_interval = sample_interval
        self._frames = deque()  # (monotonic timestamp, frame)
        self._lock = threading.Lock()
        self._ready = threading.Event()
        self._stop = threading.Event()
        self._thread = None
        self.available = False

    def start(self):
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def wait_until_ready(self, timeout=10.0) -> bool:
        """Block until the first frame arrives (or the camera fails). Returns availability."""
        self._ready.wait(timeout)
        return self.available

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)

    def frames_since(self, since: float, max_frames: int):
        """Up to `max_frames` frames captured after `since`, evenly spread over that period.

        Falls back to the most recent frame if none were captured in the period.
        """
        with self._lock:
            frames = [frame for ts, frame in self._frames if ts >= since]
            if not frames and self._frames:
                frames = [self._frames[-1][1]]
        if len(frames) > max_frames:
            picks = np.linspace(0, len(frames) - 1, max_frames).round().astype(int)
            frames = [frames[i] for i in picks]
        return frames

    def _run(self):
        cap = cv2.VideoCapture(self.index)
        if not cap.isOpened():
            print("Error: could not open webcam; continuing without emotion detection.")
            self._ready.set()
            return
        last_sample = 0.0
        try:
            while not self._stop.is_set():
                ok, frame = cap.read()
                if not ok:
                    print("Error: failed to grab frame from webcam.")
                    break
                now = time.monotonic()
                if now - last_sample >= self.sample_interval:
                    last_sample = now
                    with self._lock:
                        self._frames.append((now, frame))
                        while self._frames and now - self._frames[0][0] > self.buffer_seconds:
                            self._frames.popleft()
                    if not self.available:
                        self.available = True
                        self._ready.set()
                if self.show_preview:
                    cv2.imshow("Webcam Feed", frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        self.show_preview = False
                        cv2.destroyWindow("Webcam Feed")
        finally:
            self.available = False
            self._ready.set()
            cap.release()
            cv2.destroyAllWindows()


class EmotionModel:
    """Loads emotion_model.json (written by model_training/train.py) and predicts probabilities."""

    def __init__(self, path=DEFAULT_MODEL_PATH):
        if not os.path.exists(path):
            raise FileNotFoundError(f"Emotion model not found: {path} (run model_training/train.py)")
        with open(path, encoding="utf-8") as f:
            self.spec = json.load(f)
        if self.spec["classes"] != EMOTIONS:
            raise ValueError(f"Model classes {self.spec['classes']} don't match {EMOTIONS}")
        self.features = self.spec["features"]
        kind = self.spec["type"]
        if kind == "xgboost":
            import xgboost as xgb
            self.booster = xgb.Booster()
            self.booster.load_model(os.path.join(os.path.dirname(path), self.spec["booster_file"]))
        elif kind not in ("logistic_regression", "pyfeat_argmax"):
            raise ValueError(f"Unknown emotion model type: {kind}")

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Rows of features (in self.features order) -> rows of probabilities over EMOTIONS."""
        kind = self.spec["type"]
        if kind == "pyfeat_argmax":
            return X / X.sum(axis=1, keepdims=True)
        if kind == "xgboost":
            return self.booster.inplace_predict(X)
        z = (X - np.array(self.spec["mean"])) / np.array(self.spec["scale"])
        logits = z @ np.array(self.spec["coef"]).T + np.array(self.spec["intercept"])
        logits -= logits.max(axis=1, keepdims=True)
        p = np.exp(logits)
        return p / p.sum(axis=1, keepdims=True)


class EmotionDetector:
    """Frames -> py-feat features -> emotion model -> mood label."""

    def __init__(self, model_path=DEFAULT_MODEL_PATH, detector=None):
        self.model = EmotionModel(model_path)
        if detector is None:
            from feat.detector import Detector
            detector = Detector(au_model="xgb")  # same settings as model_training/extract_features.py
        self.detector = detector

    def features(self, frame):
        """Feature vector of the largest detected face, or None if no usable face is found."""
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "frame.jpg")
            cv2.imwrite(path, frame)
            fex = self.detector.detect_image(path)

        table = fex.aus.reindex(columns=AU_COLUMNS).add_prefix("au_")
        emotions = fex.emotions.rename(columns=PYFEAT_EMOTIONS).reindex(columns=EMOTIONS).add_prefix("emo_")
        table = table.join(emotions).reindex(columns=self.model.features).to_numpy(dtype=float)

        valid = ~np.isnan(table).any(axis=1)
        if not valid.any():
            return None
        areas = (fex["FaceRectWidth"] * fex["FaceRectHeight"]).to_numpy(dtype=float)
        areas = np.where(valid, np.nan_to_num(areas, nan=0.0), -1.0)
        return table[int(np.argmax(areas))]

    def predict(self, frames) -> str:
        """Average the mood probabilities over all frames with a face; 'neutral' if there are none."""
        rows = []
        for frame in frames:
            try:
                features = self.features(frame)
            except Exception as e:  # a bad frame shouldn't end the conversation
                print(f"Emotion detection failed on a frame: {e}")
                continue
            if features is not None:
                rows.append(features)
        if not rows:
            print("No face detected; assuming neutral.")
            return "neutral"

        probabilities = self.model.predict_proba(np.vstack(rows)).mean(axis=0)
        emotion = EMOTIONS[int(np.argmax(probabilities))]
        top = ", ".join(f"{EMOTIONS[i]} {probabilities[i]:.0%}" for i in np.argsort(probabilities)[::-1][:3])
        print(f"Mood over {len(rows)} frame(s): {top} -> {emotion}")
        return emotion


class FurhatBartender:
    def __init__(self, furhat_host="localhost", frames_per_turn=3):
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise SystemExit("GEMINI_API_KEY is not set. Add it to a .env file (see README).")

        from furhat_remote_api import FurhatRemoteAPI
        from google import genai
        from google.genai import types

        self.furhat = FurhatRemoteAPI(furhat_host)
        client = genai.Client(api_key=api_key)
        self.chat = client.chats.create(
            model=os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL),
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                temperature=1.0,
                top_p=0.95,
            ),
        )
        self.emotions = EmotionDetector()
        self.webcam = Webcam()
        self.frames_per_turn = frames_per_turn

    def get_response(self, prompt: str) -> str:
        """Ask Gemini for the bartender's reply; never raises."""
        try:
            text = self.chat.send_message(prompt).text
        except Exception as e:
            print(f"Gemini request failed: {e}")
            return FALLBACK_REPLY
        return text.strip() if text else FALLBACK_REPLY

    def run(self):
        self.webcam.start()
        if not self.webcam.wait_until_ready():
            print("Warning: no webcam frames; every customer will be treated as neutral.")

        try:
            self.furhat.say(text=GREETING, blocking=True)
            self.furhat.gesture(name="Smile")

            while True:
                started = time.monotonic()
                heard = self.furhat.listen()
                if not heard or not heard.message:
                    continue

                frames = self.webcam.frames_since(started, self.frames_per_turn)
                emotion = self.emotions.predict(frames)
                self.furhat.gesture(name=GESTURES[emotion])

                prompt = f"({emotion}) {heard.message}"
                reply = self.get_response(prompt)
                print(f"User: {prompt}")
                print(f"Bartender: {reply}")

                self.furhat.say(text=END_TAG.sub("", reply).strip(), blocking=True)
                if END_TAG.search(reply):
                    break
        except KeyboardInterrupt:
            print("Stopped by user.")
        finally:
            self.webcam.stop()


def main():
    FurhatBartender().run()


if __name__ == "__main__":
    main()
