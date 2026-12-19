# v2 emotion model: results on KDEF

- **Data:** 2934 KDEF photos (70 people × 7 emotions × 2 sessions,
  front and half-profile angles) with a detected face; 4 photos had no face detected.
- **Evaluation:** 5-fold cross-validation grouped by person (no person appears in both training and test).
  "±" is the standard deviation of macro-F1 across the 5 folds.
- **Macro-F1** averages the F1 score of the 7 emotions equally; "accuracy, 4 v1 moods" only counts photos of
  happy / angry / sad / neutral, the moods v1 could output.
- The v1 model was trained on other data (DiffusionFER) and is applied as-is.

## All methods

| Method | macro-F1 | accuracy | accuracy, frontal | accuracy, half profile | accuracy, 4 v1 moods |
|---|---:|---:|---:|---:|---:|
| XGBoost on continuous AUs + py-feat emotions | 0.818 ± 0.026 | 81.9% | 88.5% | 78.6% | 83.6% |
| logistic regression on continuous AUs + py-feat emotions | 0.795 ± 0.023 | 79.6% | 86.8% | 76.0% | 82.5% |
| XGBoost on py-feat emotions | 0.779 ± 0.022 | 78.0% | 85.3% | 74.3% | 79.6% |
| logistic regression on py-feat emotions | 0.762 ± 0.024 | 76.2% | 82.9% | 72.9% | 80.1% |
| py-feat | 0.710 ± 0.028 | 71.7% | 80.3% | 67.4% | 76.2% |
| XGBoost on continuous AUs | 0.618 ± 0.022 | 62.2% | 75.3% | 55.7% | 62.9% |
| logistic regression on continuous AUs | 0.609 ± 0.022 | 61.3% | 74.9% | 54.5% | 62.7% |
| XGBoost on binary AUs (v1's features) | 0.568 ± 0.029 | 57.4% | 71.2% | 50.5% | 58.4% |
| logistic regression on binary AUs (v1's features) | 0.566 ± 0.027 | 57.3% | 70.4% | 50.8% | 59.5% |
| v1 model | 0.158 ± 0.012 | 23.0% | 28.6% | 20.3% | 40.3% |

**Chosen for v2: XGBoost on continuous AUs + py-feat emotions** (highest macro-F1; the v1 model is reference only).

## Per emotion

| Emotion | v1 model F1 | v2 F1 |
|---|---:|---:|
| afraid | 0.00 | 0.73 |
| angry | 0.16 | 0.72 |
| disgusted | 0.00 | 0.78 |
| happy | 0.52 | 0.97 |
| neutral | 0.34 | 0.90 |
| sad | 0.08 | 0.75 |
| surprised | 0.00 | 0.87 |

![Confusion matrices](confusion_matrices.png)
