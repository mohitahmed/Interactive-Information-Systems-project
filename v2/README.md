# The Pourfect Bartender v2

A Furhat bartender robot that reads the customer's mood from their face and adapts its replies with Gemini.
This is a follow-up to the [v1 course project](../v1/). The bartender now recognizes 7 moods instead of 4,
and its emotion model is trained on a new dataset and properly evaluated on people it has never seen.

## What changed from v1

v1 predicted valence and arousal from on/off action units and mapped them to 4 moods with fixed thresholds.
Its training dataset (DiffusionFER) is no longer available. When tested on real photos of posed emotions, v1 is
right on 23% of them, and on 40% even when only counting the 4 moods it can output.

v2 is trained on [KDEF](https://kdef.se) and predicts one of 7 emotions directly:

| | v1 | v2 |
|---|---|---|
| Moods | happy, neutral, sad, angry | happy, neutral, sad, angry, **afraid, surprised, disgusted** |
| Features from py-feat | 20 on/off action units | 20 continuous action units + py-feat's 7 emotion probabilities |
| Model | XGBoost regression to valence/arousal + thresholds | XGBoost classifier with probabilities |
| Several frames per turn | averages valence/arousal | averages the probabilities |
| Accuracy on unseen people (KDEF) | 23.0% | **81.9%** |

## Results

Measured with 5-fold cross-validation grouped by person, so every score is for people the model never saw in
training. The data is 2,934 KDEF photos: 70 people, 7 emotions, 2 photo sessions, facing the camera or turned halfway.
Random guessing would score about 14%.

| Method | macro-F1 | accuracy | facing the camera | half profile |
|---|---:|---:|---:|---:|
| **v2: XGBoost on continuous AUs + py-feat emotions** | **0.818 ± 0.026** | **81.9%** | **88.5%** | **78.6%** |
| py-feat's built-in emotion detector | 0.710 ± 0.028 | 71.7% | 80.3% | 67.4% |
| v2 setup, but with v1's on/off AUs | 0.568 ± 0.029 | 57.4% | 71.2% | 50.5% |
| v1 model, as submitted | 0.158 ± 0.012 | 23.0% | 28.6% | 20.3% |

![Where each true emotion ends up](model_training/confusion_matrices.png)

- Happy (97%) and neutral (91%) are easiest. Angry (69%) and afraid (72%) are hardest:
  angry gets confused with disgusted, and afraid with surprised.
- py-feat's emotion probabilities are the strongest feature, but adding the action units on top adds 3 to 4 points.
- The full comparison of 10 methods and the F1 score for each emotion are in
  [`model_training/results.md`](model_training/results.md).

**Caveats.** KDEF has posed expressions taken in a studio, while the bartender sees spontaneous faces through
a webcam, so expect lower accuracy in practice. The method was picked as the best of 8 candidates on the same
cross-validation, so its score is slightly optimistic. The hyperparameters were fixed in advance and not tuned.

## How it works

1. While the customer speaks, the webcam keeps a few frames of their face.
2. [py-feat](https://py-feat.org) extracts 20 continuous action units and 7 emotion probabilities from the
   largest face in each frame.
3. The emotion model ([`emotion_model.json`](emotion_model.json) + [`emotion_model_xgb.json`](emotion_model_xgb.json))
   gives a probability for each of the 7 moods. These are averaged over the frames, and the most likely mood wins.
   If no face is found, the mood is neutral.
4. Furhat makes a matching gesture:

   | Mood | Gesture |
   |---|---|
   | happy | BigSmile |
   | neutral | Smile |
   | sad | ExpressSad |
   | angry | Thoughtful |
   | afraid | Nod |
   | surprised | Surprise |
   | disgusted | BrowFrown |

5. The customer's words are sent to Gemini prefixed with the mood, e.g. `(afraid) Is that a spider?`.
   The system prompt says how to respond to each mood, and to trust the customer's words when they clearly
   contradict the camera. The conversation ends when Gemini says goodbye.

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

`tests/test_bartender.py` checks the emotion model, the feature pipeline and the conversation loop with
py-feat, Furhat and Gemini replaced by fakes, so it needs no robot, camera or API key:

```bash
python tests/test_bartender.py
```

## Retraining

KDEF is free for research but may not be redistributed, so it is not included in this repository. To retrain:

1. Request and download "The original KDEF & AKDEF" from https://kdef.se and unzip it into `data/`
   at the repository root.
2. From the repository root, extract py-feat features. This takes about 2 seconds per photo, about 1h45 for
   the 2,938 photos. It saves progress as it goes, so you can stop it and run it again to continue.

   ```bash
   python v2/model_training/extract_features.py --kdef data/KDEF_and_AKDEF/KDEF_and_AKDEF/KDEF
   ```

   Only front and half-profile photos are used (`--angles S,HL,HR`), since a bartender's customers face it.
   Two files with non-standard names in the dataset (`AF31V.JPG`, `AM31H.JPG`) are skipped.
3. Train and evaluate:

   ```bash
   python v2/model_training/train.py
   ```

   This writes `emotion_model.json` (plus `emotion_model_xgb.json` if XGBoost wins) to `v2/`,
   and `results.md` and `confusion_matrices.png` to `v2/model_training/`.

## Fixes applied to v1 since the course submission

These fixes are in [`v1/`](../v1/), and v2 is built on top of them.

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
- Pinned dependency versions (including torch, torchvision and scipy versions that work with py-feat 0.6.2)
  and added `.env.example` and `.gitignore`.

## Dataset credit

Lundqvist, D., Flykt, A., & Öhman, A. (1998). *The Karolinska Directed Emotional Faces – KDEF*.
CD ROM from Department of Clinical Neuroscience, Psychology section, Karolinska Institutet, ISBN 91-630-7164-9.
