"""
OPTIONAL (only after the baseline works) - Random Forest / SVM on the SAME segment
features, SAME source-level split (train = DEV folds, test = TEST folds).

Also records model size on disk and prediction latency: the first Edge-AI measurement
(Research Track C) comes for free from this script.

Outputs: results/tables/ml_comparison.csv
"""
import pickle, time
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import config as C
import utils as U


def main():
    rows = []
    base = pd.read_csv(C.TAB_DIR / "baseline_metrics.csv")
    for audio in ("resampled", "filtered"):
        seg = pd.read_csv(C.TAB_DIR / f"segments_{audio}.csv")
        tr = seg[seg.fold.isin(C.DEV_FOLDS)]
        te = seg[seg.fold.isin(C.TEST_FOLDS)]
        Xtr, ytr = tr[U.FEATURE_COLS], tr.label
        Xte, yte = te[U.FEATURE_COLS], te.label
        models = {
            "RandomForest": make_pipeline(SimpleImputer(strategy="median"),
                RandomForestClassifier(n_estimators=100, class_weight="balanced",
                                       random_state=C.RANDOM_SEED)),
            "SVM_RBF": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                SVC(kernel="rbf", class_weight="balanced", random_state=C.RANDOM_SEED)),
        }
        for name, mdl in models.items():
            mdl.fit(Xtr, ytr)
            t0 = time.perf_counter(); pred = mdl.predict(Xte)
            lat = 1000 * (time.perf_counter() - t0) / len(Xte)
            m = U.binary_metrics(yte, pred)
            ext = seg[seg.fold == 0]
            if len(ext):                              # external Donate-a-Cry cries, recall only
                m["external_cry_recall"] = float(mdl.predict(ext[U.FEATURE_COLS]).mean())
            m.update(variant=f"{audio}|{name}", n_test_segments=len(te),
                     latency_ms_per_segment=lat, model_size_kB=len(pickle.dumps(mdl)) / 1024)
            rows.append(m)
    out = pd.DataFrame(rows)
    cols = ["variant", "n_test_segments", "tp", "fp", "tn", "fn", "accuracy", "precision", "recall",
            "f1", "fpr", "latency_ms_per_segment", "model_size_kB"]
    out = out[cols + (["external_cry_recall"] if "external_cry_recall" in out else [])]
    out.to_csv(C.TAB_DIR / "ml_comparison.csv", index=False)
    pd.set_option("display.width", 200)
    print("ML (same features, same split) vs rule baseline")
    print(out.round(3).to_string(index=False))
    print("\nRule baseline for reference:")
    print(base[["variant", "accuracy", "precision", "recall", "f1", "fpr"]].round(3).to_string(index=False))
    print("\nNote: a few dozen cry clips cannot support strong generalisation claims.")


if __name__ == "__main__":
    main()
