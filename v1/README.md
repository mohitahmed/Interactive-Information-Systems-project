# The Pourfect Bartender (v1)

A bartender robot built with [Furhat](https://furhat.io) and Gemini that adapts its replies to the customer's mood,
which it reads from their face through a webcam.

This is the Interactive Information Systems (IIS) course project (Group 17).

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
