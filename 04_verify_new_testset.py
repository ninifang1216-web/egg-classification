# -*- coding: utf-8 -*-
"""
04_verify_new_testset.py -- Step 4: Validation Process
================================================================================

"""
import glob
import os

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report

from egg_vision import extract_features

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
FEATURES = ["si", "circularity", "solidity", "symmetry"]
DEFORMED = "deformed"
EXTS = (".jpg", ".jpeg", ".png", ".bmp")


def load_features_from(data_dir):
    """Walk through the test set folder; return (feature table, manual labels)."""
    rows, labels, skipped = [], [], []
    for cls in sorted(os.listdir(data_dir)):
        folder = os.path.join(data_dir, cls)
        if not os.path.isdir(folder):
            continue
        for f in sorted(glob.glob(os.path.join(folder, "*"))):
            if not f.lower().endswith(EXTS):
                continue
            feats = extract_features(f)
            if feats is None:
                skipped.append(f)
                continue
            rows.append({
                "file": os.path.relpath(f, BASE_DIR).replace("\\", "/"),
                "true_label": cls,                       # manual annotation = folder name
                **{k: feats[k] for k in FEATURES},
            })
    return pd.DataFrame(rows), skipped


def main():
    # 1) Decide which test set to use
    test_dir = os.path.join(BASE_DIR, "data_test")
    using_sample = False
    if not os.path.isdir(test_dir):
        test_dir = os.path.join(BASE_DIR, "data_test_sample")
        using_sample = True
        if not os.path.isdir(test_dir):
            print("Cannot find data_test/ or data_test_sample/.")
            print("Please create data_test/{},{},{},{} and put manually annotated photos in them.".format(
                "normal", "elongated", "round", "deformed"))
            return
        print("[Hint] no data_test/ yet; falling back to the mock test set data_test_sample/ produced by 01.")
        print("       For the real verification, replace it with your own 50 annotated photos.\n")

    # 2) Load models
    model_files = sorted(glob.glob(os.path.join(MODEL_DIR, "*.joblib")))
    if not model_files:
        print("No trained models found! Run 03_train_and_evaluate.py first.")
        return
    models = {os.path.splitext(os.path.basename(p))[0]: joblib.load(p)
              for p in model_files}

    # 3) Extract test set features
    df, skipped = load_features_from(test_dir)
    if df.empty:
        print("No test images could be analyzed.")
        return
    if skipped:
        print("[skip] {} images could not be parsed: {}".format(len(skipped), [os.path.basename(s) for s in skipped]))

    classes = sorted(set(df["true_label"]))
    X = df[FEATURES].to_numpy()
    y_true = df["true_label"].to_numpy()

    # 4) Predict and compare, one model at a time
    print("=" * 66)
    print("Test set: {} ({} images)".format(os.path.basename(test_dir), len(df)))
    print("=" * 66)
    wrong_records = []
    for name, model in models.items():
        y_pred = model.predict(X)
        acc = accuracy_score(y_true, y_pred) * 100
        print("\n### Model: {} ###".format(name))
        print("Overall Accuracy = {:.1f}%  ({}/{})".format(
            acc, int(round(acc / 100 * len(df))), len(df)))
        if DEFORMED in classes:
            # Brief's formula: Recall = deformed eggs correctly detected / total deformed eggs
            n_def = int((y_true == DEFORMED).sum())
            n_hit = int(((y_true == DEFORMED) & (y_pred == DEFORMED)).sum())
            rec = (n_hit / n_def * 100) if n_def else 0.0
            print("Deformed Recall = {:.1f}%  ({} of {} deformed eggs correctly detected)".format(
                rec, n_hit, n_def))
        print(classification_report(y_true, y_pred, labels=classes, digits=3))

        wrong = df[y_true != y_pred].copy()
        wrong["predicted"] = y_pred[y_true != y_pred]
        if len(wrong):
            print("Misclassified images (worth opening to check -- may be mislabeled or poor photo quality):")
            for _, r in wrong.iterrows():
                print("   {}  true={}  predicted={}".format(
                    r["file"], r["true_label"], r["predicted"]))
                wrong_records.append({
                    "model": name, "file": r["file"],
                    "true": r["true_label"], "predicted": r["predicted"],
                })
        else:
            print("All correct!")

    # 5) Save results
    out = os.path.join(BASE_DIR, "results", "verification_report.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    if wrong_records:
        pd.DataFrame(wrong_records).to_csv(out, index=False, encoding="utf-8-sig")
        print("\nMisclassification details saved to results/verification_report.csv")
    print("\nVerification complete. If accuracy/recall is unsatisfactory, go back to 02/03 to check the features or add more data.")


if __name__ == "__main__":
    main()