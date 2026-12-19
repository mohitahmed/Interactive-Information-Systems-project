"""Extract py-feat features from KDEF photos into a CSV.

For every photo it records the label (emotion), the person (used to keep people out of
both train and test) and, for the largest detected face:
  - au_*   continuous action units from py-feat's XGB AU model (v2 features)
  - emo_*  py-feat's built-in emotion probabilities (v2 features, and a baseline)
  - svm_*  binary action units from py-feat's SVM AU model (what the v1 model expects)
  - head pose (Pitch, Roll, Yaw) and face box

Resumable: photos already in the output CSV are skipped.

Usage (from the repo root):
    python v2/model_training/extract_features.py --kdef data/KDEF_and_AKDEF/KDEF_and_AKDEF/KDEF
"""

import argparse
import os
import re
import sys
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from emotions import AU_COLUMNS, EMOTIONS, KDEF_CODES  # noqa: E402

PYFEAT_EMOTIONS = ["anger", "disgust", "fear", "happiness", "sadness", "surprise", "neutral"]
FILENAME = re.compile(r"^([AB])([FM])(\d\d)(AF|AN|DI|HA|NE|SA|SU)(FL|FR|HL|HR|S)\.JPG$", re.IGNORECASE)


def list_photos(kdef_dir, angles):
    rows, skipped = [], []
    for folder in sorted(os.listdir(kdef_dir)):
        for name in sorted(os.listdir(os.path.join(kdef_dir, folder))):
            m = FILENAME.match(name)
            if not m:
                skipped.append(f"{folder}/{name}")
                continue
            session, gender, number, code, angle = (g.upper() for g in m.groups())
            if angle not in angles:
                continue
            rows.append({
                "file": f"{folder}/{name}",
                "person": f"{gender}{number}",
                "session": session,
                "angle": angle,
                "emotion": KDEF_CODES[code],
            })
    if skipped:
        print(f"Skipped {len(skipped)} file(s) with unrecognised names: {skipped}")
    return pd.DataFrame(rows)


def largest_faces(fex):
    """One row per input image: the largest face, or NaNs if none was found."""
    fex = fex.copy()
    fex["_area"] = (fex["FaceRectWidth"] * fex["FaceRectHeight"]).fillna(-1)
    best = fex.sort_values("_area", ascending=False).groupby("input", sort=False).head(1)
    return best.set_index("input")


def extract(detector_xgb, detector_svm, paths):
    xgb = largest_faces(detector_xgb.detect_image(paths, batch_size=len(paths)))
    svm = largest_faces(detector_svm.detect_image(paths, batch_size=len(paths)))
    out = pd.DataFrame(index=paths)
    for col in ["FaceScore", "FaceRectWidth", "FaceRectHeight", "Pitch", "Roll", "Yaw"]:
        out[col] = xgb[col].reindex(paths).to_numpy()
    for au in AU_COLUMNS:
        out[f"au_{au}"] = xgb[au].reindex(paths).to_numpy()
        out[f"svm_{au}"] = svm[au].reindex(paths).to_numpy()
    for ours, theirs in zip(EMOTIONS_PYFEAT_ORDER, PYFEAT_EMOTIONS):
        out[f"emo_{ours}"] = xgb[theirs].reindex(paths).to_numpy()
    return out.reset_index(drop=True)


# py-feat's emotion names -> ours, in py-feat's column order
EMOTIONS_PYFEAT_ORDER = ["angry", "disgusted", "afraid", "happy", "sad", "surprised", "neutral"]
assert sorted(EMOTIONS_PYFEAT_ORDER) == sorted(EMOTIONS)

OUTPUT_COLUMNS = (
    ["file", "person", "session", "angle", "emotion",
     "FaceScore", "FaceRectWidth", "FaceRectHeight", "Pitch", "Roll", "Yaw"]
    + [f"au_{au}" for au in AU_COLUMNS]
    + [f"svm_{au}" for au in AU_COLUMNS]
    + [f"emo_{e}" for e in EMOTIONS]
)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--kdef", required=True, help="KDEF folder containing AF01, AF02, ... subfolders")
    parser.add_argument("--out", default="data/kdef_features.csv")
    parser.add_argument("--angles", default="S,HL,HR",
                        help="comma-separated angles: S (straight), HL/HR (half), FL/FR (full profile)")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None, help="only process this many photos (for testing)")
    args = parser.parse_args()

    photos = list_photos(args.kdef, set(args.angles.upper().split(",")))
    if args.limit:
        photos = photos.head(args.limit)
    done = set(pd.read_csv(args.out)["file"]) if os.path.exists(args.out) else set()
    todo = photos[~photos["file"].isin(done)].reset_index(drop=True)
    print(f"{len(photos)} photos selected, {len(done)} already done, {len(todo)} to process")
    if todo.empty:
        return

    from feat.detector import Detector  # slow import, only when needed
    detector_xgb = Detector(au_model="xgb")  # default face/landmark/emotion models
    detector_svm = Detector(au_model="svm")  # same AU model the v1 regressor was trained on

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    start = time.time()
    for i in range(0, len(todo), args.batch_size):
        batch = todo.iloc[i:i + args.batch_size].reset_index(drop=True)
        paths = [os.path.join(args.kdef, f) for f in batch["file"]]
        try:
            features = extract(detector_xgb, detector_svm, paths)
        except Exception as e:  # e.g. an unreadable image: retry the batch one photo at a time
            print(f"Batch failed ({e}); retrying one by one")
            parts = []
            for p in paths:
                try:
                    parts.append(extract(detector_xgb, detector_svm, [p]))
                except Exception as e2:
                    print(f"  failed: {p}: {e2}")
                    parts.append(pd.DataFrame(index=[0]))
            features = pd.concat(parts, ignore_index=True)
        rows = pd.concat([batch, features], axis=1).reindex(columns=OUTPUT_COLUMNS)
        rows.to_csv(args.out, mode="a", header=not os.path.exists(args.out), index=False)

        n = min(i + args.batch_size, len(todo))
        rate = (time.time() - start) / n
        print(f"{n}/{len(todo)} photos, {rate:.2f}s/photo, ~{rate * (len(todo) - n) / 60:.0f} min left", flush=True)


if __name__ == "__main__":
    main()
