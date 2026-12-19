"""Train and evaluate the v2 emotion model on KDEF features (from extract_features.py).

Every method is scored with 5-fold cross-validation grouped by person: a person's photos are
never in both the training and the test part, so scores reflect faces the model has never seen.

Methods compared:
  - v1 model        the original pipeline: binary SVM AUs -> XGBoost valence/arousal -> 4 moods
  - py-feat         py-feat's built-in emotion detector (most likely of its 7 emotions)
  - classifiers     logistic regression and XGBoost on different feature sets

The best method by macro-F1 is refit on all photos and exported to v2/emotion_model.json
(plus v2/emotion_model_xgb.json if it is an XGBoost model). Writes results.md and
confusion_matrices.png next to this script.

Usage (from the repo root):
    python v2/model_training/train.py --features data/kdef_features.csv
"""

import argparse
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
V2 = os.path.dirname(HERE)
sys.path.insert(0, V2)
from emotions import AU_COLUMNS, EMOTIONS  # noqa: E402

V1_MODEL = os.path.join(V2, "..", "v1", "xgboost_model.json")
SEED = 42
N_FOLDS = 5

FEATURE_SETS = {
    "binary AUs (v1's features)": [f"svm_{au}" for au in AU_COLUMNS],
    "continuous AUs": [f"au_{au}" for au in AU_COLUMNS],
    "py-feat emotions": [f"emo_{e}" for e in EMOTIONS],
    "continuous AUs + py-feat emotions": [f"au_{au}" for au in AU_COLUMNS] + [f"emo_{e}" for e in EMOTIONS],
}

# py-feat 0.6.2's AU and emotion models are trained on frontal-ish faces; KDEF's full
# profiles are excluded at extraction (see extract_features.py --angles).


def make_logreg():
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))


def make_xgb():
    return xgb.XGBClassifier(
        n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8,
        colsample_bytree=0.8, random_state=SEED, n_jobs=-1,
    )


MODELS = {"logistic regression": make_logreg, "XGBoost": make_xgb}


def v1_predict(df):
    """The v1 bartender pipeline (same thresholds as v1/bartender.py)."""
    booster = xgb.Booster()
    booster.load_model(V1_MODEL)
    va = booster.inplace_predict(df[FEATURE_SETS["binary AUs (v1's features)"]].to_numpy(float))
    v, a = va[:, 0], va[:, 1]
    return np.select(
        [(v > 0.1) & (a > 0.1), (v < -0.1) & (a > 0.1), (v < -0.1) & (a < -0.1)],
        ["happy", "angry", "sad"], default="neutral",
    )


def pyfeat_predict(df):
    cols = FEATURE_SETS["py-feat emotions"]
    return np.array(EMOTIONS)[df[cols].to_numpy().argmax(axis=1)]


def cross_validated_predictions(df, make_model, features, folds):
    y = df["emotion"].map(EMOTIONS.index).to_numpy()
    X = df[features].to_numpy(float)
    pred = np.empty(len(df), dtype=object)
    for train, test in folds:
        model = make_model().fit(X[train], y[train])
        pred[test] = np.array(EMOTIONS)[model.predict(X[test]).astype(int)]
    return pred


def scores(df, pred, folds):
    y = df["emotion"].to_numpy()
    four = df["emotion"].isin(["happy", "angry", "sad", "neutral"]).to_numpy()
    frontal = (df["angle"] == "S").to_numpy()
    per_fold = [f1_score(y[test], pred[test], labels=EMOTIONS, average="macro", zero_division=0)
                for _, test in folds]
    return {
        "macro-F1": f1_score(y, pred, labels=EMOTIONS, average="macro", zero_division=0),
        "macro-F1 spread": np.std(per_fold),
        "accuracy": accuracy_score(y, pred),
        "accuracy, frontal": accuracy_score(y[frontal], pred[frontal]),
        "accuracy, half profile": accuracy_score(y[~frontal], pred[~frontal]),
        "accuracy, 4 v1 moods": accuracy_score(y[four], pred[four]),
    }


def export(name, df, out_dir):
    """Refit the chosen method on all photos and write it in a version-independent format."""
    if name == "py-feat":
        spec = {"type": "pyfeat_argmax", "features": FEATURE_SETS["py-feat emotions"]}
    else:
        model_name, feature_name = name.split(" on ", 1)
        features = FEATURE_SETS[feature_name]
        X, y = df[features].to_numpy(float), df["emotion"].map(EMOTIONS.index).to_numpy()
        model = MODELS[model_name]().fit(X, y)
        if model_name == "logistic regression":
            scaler, logreg = model.named_steps["standardscaler"], model.named_steps["logisticregression"]
            spec = {
                "type": "logistic_regression",
                "features": features,
                "mean": scaler.mean_.tolist(),
                "scale": scaler.scale_.tolist(),
                "coef": logreg.coef_.tolist(),
                "intercept": logreg.intercept_.tolist(),
            }
        else:
            booster_file = "emotion_model_xgb.json"
            model.get_booster().save_model(os.path.join(out_dir, booster_file))
            spec = {"type": "xgboost", "features": features, "booster_file": booster_file,
                    "xgboost_version": xgb.__version__}
    spec.update({"name": name, "classes": EMOTIONS, "trained_on": f"KDEF, {len(df)} photos"})
    path = os.path.join(out_dir, "emotion_model.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(spec, f, indent=1)
    return path


def plot_confusions(df, panels, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    # Sequential one-hue blue ramp, light (near 0) -> dark
    ramp = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
    cmap = LinearSegmentedColormap.from_list("blue", ["#ffffff"] + ramp)
    ink, ink_secondary = "#191919", "#666666"

    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 5.6), constrained_layout=True)
    for ax, (title, pred) in zip(axes, panels):
        cm = confusion_matrix(df["emotion"], pred, labels=EMOTIONS, normalize="true") * 100
        ax.imshow(cm, cmap=cmap, vmin=0, vmax=100)
        # 2px surface gap between cells (inner edges only, so outer cells aren't clipped)
        for k in range(1, len(EMOTIONS)):
            ax.axhline(k - 0.5, color="white", lw=2)
            ax.axvline(k - 0.5, color="white", lw=2)
        ax.set_xlim(-0.5, len(EMOTIONS) - 0.5)
        ax.set_ylim(len(EMOTIONS) - 0.5, -0.5)
        for i in range(len(EMOTIONS)):
            for j in range(len(EMOTIONS)):
                if cm[i, j] >= 1:
                    ax.text(j, i, f"{cm[i, j]:.0f}", ha="center", va="center", fontsize=9,
                            color="white" if cm[i, j] >= 50 else ink)
        ax.set_xticks(range(len(EMOTIONS)), EMOTIONS, rotation=45, ha="right", color=ink_secondary)
        ax.set_yticks(range(len(EMOTIONS)), EMOTIONS, color=ink_secondary)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_xlabel("predicted", color=ink_secondary)
        ax.set_title(title, color=ink, fontsize=11, loc="left")
    axes[0].set_ylabel("true emotion", color=ink_secondary)
    fig.suptitle("Where each true emotion ends up (% of that emotion's photos, people unseen in training)",
                 color=ink, fontsize=12, x=0.01, ha="left")
    fig.savefig(path, dpi=150, facecolor="white")


def results_table(results):
    cols = ["macro-F1", "accuracy", "accuracy, frontal", "accuracy, half profile", "accuracy, 4 v1 moods"]
    lines = ["| Method | " + " | ".join(cols) + " |", "|---|" + "---:|" * len(cols)]
    for name, r in sorted(results.items(), key=lambda kv: -kv[1]["macro-F1"]):
        cells = [f"{r['macro-F1']:.3f} ± {r['macro-F1 spread']:.3f}"] + [f"{r[c]:.1%}" for c in cols[1:]]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--features", default="data/kdef_features.csv")
    parser.add_argument("--out-dir", default=V2, help="where emotion_model.json goes")
    args = parser.parse_args()

    raw = pd.read_csv(args.features)
    needed = [c for cols in FEATURE_SETS.values() for c in cols]
    df = raw.dropna(subset=needed).reset_index(drop=True)
    print(f"{len(df)} photos with a detected face ({len(raw) - len(df)} without), "
          f"{df['person'].nunique()} people")

    folds = list(StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
                 .split(df, df["emotion"], groups=df["person"]))
    for train, test in folds:
        assert not set(df["person"].iloc[train]) & set(df["person"].iloc[test])

    preds = {"v1 model": v1_predict(df), "py-feat": pyfeat_predict(df)}
    for model_name, make_model in MODELS.items():
        for feature_name, features in FEATURE_SETS.items():
            name = f"{model_name} on {feature_name}"
            print(f"cross-validating {name} ...")
            preds[name] = cross_validated_predictions(df, make_model, features, folds)

    results = {name: scores(df, pred, folds) for name, pred in preds.items()}
    table = results_table(results)
    print("\n" + table + "\n")

    best = max((n for n in results if n != "v1 model"), key=lambda n: results[n]["macro-F1"])
    model_path = export(best, df, args.out_dir)
    print(f"best: {best} -> {model_path}")

    plot_path = os.path.join(HERE, "confusion_matrices.png")
    plot_confusions(df, [("v1 model", preds["v1 model"]), ("py-feat built-in", preds["py-feat"]),
                         (f"v2: {best}", preds[best])], plot_path)

    y = df["emotion"].to_numpy()
    per_class = f1_score(y, preds[best], labels=EMOTIONS, average=None)
    per_class_v1 = f1_score(y, preds["v1 model"], labels=EMOTIONS, average=None, zero_division=0)
    class_lines = ["| Emotion | v1 model F1 | v2 F1 |", "|---|---:|---:|"] + [
        f"| {e} | {a:.2f} | {b:.2f} |" for e, a, b in zip(EMOTIONS, per_class_v1, per_class)]

    report = f"""# v2 emotion model: results on KDEF

- **Data:** {len(df)} KDEF photos ({df['person'].nunique()} people × 7 emotions × 2 sessions,
  front and half-profile angles) with a detected face; {len(raw) - len(df)} photos had no face detected.
- **Evaluation:** {N_FOLDS}-fold cross-validation grouped by person (no person appears in both training and test).
  "±" is the standard deviation of macro-F1 across the {N_FOLDS} folds.
- **Macro-F1** averages the F1 score of the 7 emotions equally; "accuracy, 4 v1 moods" only counts photos of
  happy / angry / sad / neutral, the moods v1 could output.
- The v1 model was trained on other data (DiffusionFER) and is applied as-is.

## All methods

{table}

**Chosen for v2: {best}** (highest macro-F1; the v1 model is reference only).

## Per emotion

{chr(10).join(class_lines)}

![Confusion matrices](confusion_matrices.png)
"""
    with open(os.path.join(HERE, "results.md"), "w", encoding="utf-8") as f:
        f.write(report)
    print("wrote results.md and confusion_matrices.png")


if __name__ == "__main__":
    main()
