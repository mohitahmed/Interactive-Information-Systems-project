"""The Pourfect Bartender: a Furhat bartender that adapts to the customer's mood.

Pipeline per turn:
    webcam frames while the customer speaks
    -> py-feat action units (AUs) for the largest face
    -> XGBoost regressor predicts valence / arousal (averaged over frames)
    -> mapped to happy / angry / sad / neutral
    -> Furhat gesture + emotion-tagged prompt to Gemini
"""

import os
import re
import tempfile
import threading
import time
from collections import deque

import cv2
import numpy as np
import xgboost as xgb
from dotenv import load_dotenv
from feat.detector import Detector
from furhat_remote_api import FurhatRemoteAPI
from google import genai
from google.genai import types

load_dotenv()

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL_PATH = os.path.join(HERE, "xgboost_model.json")
DEFAULT_GEMINI_MODEL = "gemini-flash-latest"

# Feature order the model was trained on (see model_training/ notebook).
AU_COLUMNS = [
    "AU01", "AU02", "AU04", "AU05", "AU06", "AU07", "AU09", "AU10", "AU11", "AU12",
    "AU14", "AU15", "AU17", "AU20", "AU23", "AU24", "AU25", "AU26", "AU28", "AU43",
]

# Furhat built-in gestures shown in reaction to the customer's mood.
GESTURES = {
    "happy": "BigSmile",
    "neutral": "Smile",
    "sad": "ExpressSad",
    "angry": "Thoughtful",
}

SYSTEM_PROMPT = (
    "You are a bartender. Consider each prompt is from the customer. "
    "Before the prompt, in brackets, there will be the emotion of the customer. "
    "For example, a prompt can be like -\n\n\"(sad) This day sucks.\"\n\n"
    "You will give responses as a bartender and will respond according to the mood of the customer. "
    "If they are sad or angry try to alleviate their mood, and if they are already happy you should also give happy responses. "
    "Your response will be short, maximum 2 lines. "
    "If the customer says goodbye, farewell, or similar, respond with a goodbye message and add '[END]' at the end of your response."
)

GREETING = "Hello, I'm your bartender today. How can I help you?"
FALLBACK_REPLY = "Sorry, I didn't quite catch that. Could you say it again?"
END_TAG = re.compile(r"\[\s*END\s*\]", re.IGNORECASE)


def classify_valence_arousal(valence: float, arousal: float) -> str:
    """Map a valence/arousal prediction to one of the four moods the bartender reacts to."""
    if valence > 0.1 and arousal > 0.1:
        return "happy"
    if valence < -0.1 and arousal > 0.1:
        return "angry"
    if valence < -0.1 and arousal < -0.1:
        return "sad"
    return "neutral"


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


class EmotionDetector:
    """Frames -> py-feat AUs -> XGBoost valence/arousal -> mood label."""

    def __init__(self, model_path=DEFAULT_MODEL_PATH, detector=None):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Emotion model not found: {model_path}")
        self.model = xgb.Booster()
        self.model.load_model(model_path)
        # The model was trained on the binary outputs of py-feat's SVM AU model.
        self.detector = detector if detector is not None else Detector(au_model="svm")

    def action_units(self, frame):
        """AU vector of the largest detected face, or None if no usable face is found."""
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "frame.jpg")
            cv2.imwrite(path, frame)
            fex = self.detector.detect_image(path)

        aus = fex.aus.reindex(columns=AU_COLUMNS).to_numpy(dtype=float)
        valid = ~np.isnan(aus).any(axis=1)
        if not valid.any():
            return None
        areas = (fex["FaceRectWidth"] * fex["FaceRectHeight"]).to_numpy(dtype=float)
        areas = np.where(valid, np.nan_to_num(areas, nan=0.0), -1.0)
        return aus[int(np.argmax(areas))]

    def predict(self, frames) -> str:
        """Average valence/arousal over all frames with a face; 'neutral' if there are none."""
        rows = []
        for frame in frames:
            try:
                aus = self.action_units(frame)
            except Exception as e:  # a bad frame shouldn't end the conversation
                print(f"Emotion detection failed on a frame: {e}")
                continue
            if aus is not None:
                rows.append(aus)
        if not rows:
            print("No face detected; assuming neutral.")
            return "neutral"

        valence, arousal = self.model.inplace_predict(np.vstack(rows)).mean(axis=0)
        emotion = classify_valence_arousal(valence, arousal)
        print(f"Valence {valence:.2f}, arousal {arousal:.2f} over {len(rows)} frame(s) -> {emotion}")
        return emotion


class FurhatBartender:
    def __init__(self, furhat_host="localhost", frames_per_turn=3):
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise SystemExit("GEMINI_API_KEY is not set. Add it to a .env file (see README).")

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
