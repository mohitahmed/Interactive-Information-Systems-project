# The Pourfect Bartender (v1)

A bartender robot built with [Furhat](https://furhat.io) and Gemini that adapts its replies to the customer's mood,
which it reads from their face through a webcam.

This is the original Interactive Information Systems (IIS) course project (Group 17), with bug fixes applied afterwards.
See [Changes since the course submission](#changes-since-the-course-submission).

## How it works

1. While the customer speaks, the webcam keeps a few frames of their face.
2. [py-feat](https://py-feat.org) extracts 20 facial action units (AUs) from the largest face in each frame.
3. An XGBoost model ([`xgboost_model.json`](xgboost_model.json)) predicts valence and arousal from the AUs,
   averaged over the frames.
4. Valence and arousal are mapped to a mood:

   | Valence | Arousal | Mood |
   |---|---|---|
   | > 0.1 | > 0.1 | happy |
   | < -0.1 | > 0.1 | angry |
   | < -0.1 | < -0.1 | sad |
   | otherwise | | neutral |

5. Furhat makes a matching gesture, and the customer's words are sent to Gemini prefixed with the mood,
   e.g. `(sad) This day sucks.` Gemini answers in at most two lines, and the conversation ends when it says goodbye.

The model was trained in [`model_training/IIS_subsystem_with_AU.ipynb`](model_training/IIS_subsystem_with_AU.ipynb)
on the DiffusionFER `DiffusionEmotion_S` dataset (about 1,300 images with valence/arousal labels).
Test-set MSE: 0.079 for valence and 0.032 for arousal.
The dataset is no longer available for download, so the notebook can't currently be re-run.

## Setup

Requires Python 3.10 or 3.11, a webcam, and the Furhat SDK desktop launcher (from https://furhat.io/login).

```bash
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and set your Gemini API key:

```bash
GEMINI_API_KEY=your_api_key_here
```

## Usage

1. Start the Furhat SDK desktop launcher and start the Remote API.
2. Run:

   ```bash
   python bartender.py
   ```

Say goodbye to end the conversation, or press Ctrl+C. Press `q` in the webcam window to hide the preview.

## Tests

`tests/test_bartender.py` checks the emotion pipeline and the conversation loop with py-feat, Furhat and
Gemini replaced by fakes, so it needs no robot, camera or API key:

```bash
python tests/test_bartender.py
```

## Changes since the course submission

**Bartender (`bartender.py`)**
- The webcam snapshot was taken *before* the customer spoke. Mood is now read from frames captured while they speak,
  averaged over up to 3 frames.
- Two threads read from the same camera at once. Now one thread owns the camera and shares frames safely.
- Furhat started listening while it was still talking. Speech now waits until it's finished (`blocking=True`).
- Errors like `"Error: Detection Failed"` were sent to Gemini as the customer's mood. Failures now fall back to `neutral`.
- Images with no face or several faces broke the model input. Now the largest face is used, and no face counts as neutral.
- Snapshots were written to the working folder every turn. Frames are now only written to a temporary file for py-feat.
- A Gemini error ended the whole conversation. Now the bartender asks the customer to repeat themselves.
- The `[END]` tag is matched in any case. The angry gesture is now `Thoughtful` instead of `Surprise`.
- Moved from the deprecated `google-generativeai` package and the retired `gemini-2.0-flash-exp` model
  to `google-genai` and `gemini-flash-latest` (can be changed with `GEMINI_MODEL`).
- Fixed a missing space in the system prompt ("responsesYour").

**Model**
- `xgboost_model.joblib` (a pickle that breaks across XGBoost versions) was replaced with `xgboost_model.json`.
  It gives identical predictions, checked with XGBoost 2.1 to 3.4.

**Notebook**
- Removed cells that evaluated a deleted Keras model (their output didn't belong to the XGBoost model).
- Fixed AU extraction: it stored whole DataFrames per image (which needed a string-parsing workaround),
  and failed images got wrongly named columns.
- Added a cell that exports the model to JSON. Removed unused TensorFlow/VGG16 imports.

**Project**
- Pinned dependency versions and added `.env.example` and `.gitignore`.
