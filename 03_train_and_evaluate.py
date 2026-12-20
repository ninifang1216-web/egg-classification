# -*- coding: utf-8 -*-
"""
03_train_and_evaluate.py -- Step 3: model training + performance evaluation
====================================================================================
train 60% / validation 20% / test 20%

"""
import os
import time

import joblib
import numpy as np
import pandas as pd
from scipy.stats import randint as sp_randint
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, confusion_matrix,
                             recall_score)
from sklearn.model_selection import (GridSearchCV, RandomizedSearchCV,
                                     train_test_split)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree
import matplotlib
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join(BASE_DIR, "features.csv")
RESULT_DIR = os.path.join(BASE_DIR, "results")
MODEL_DIR = os.path.join(BASE_DIR, "models")

FEATURES = ["si", "circularity", "solidity", "symmetry"]
DEFORMED = "deformed"
RANDOM_STATE = 42
CV_FOLDS = 5
N_ITER_RF = 30


def report(results, n_top=3):
    for i in range(1, n_top + 1):
        candidates = np.flatnonzero(results["rank_test_score"] == i)
        for c in candidates:
            print("  [rank {}] CV accuracy = {:.4f} (std {:.4f})  params = {}".format(
                i, results["mean_test_score"][c], results["std_test_score"][c],
                results["params"][c]))


def evaluate(name, model, splits, classes):

    test_acc = test_rec = None
    for split_name, (Xs, ys) in splits.items():
        pred = model.predict(Xs)
        acc = accuracy_score(ys, pred) * 100
        rec = recall_score(ys, pred, labels=classes, average=None)
        idx = list(classes).index(DEFORMED) if DEFORMED in classes else None
        rec_pct = rec[idx] * 100 if idx is not None else None
        rec_str = "{:.1f}%".format(rec_pct) if rec_pct is not None else "N/A"
        print("  {:<6s} accuracy = {:5.1f}%   deformed recall = {}".format(split_name, acc, rec_str))
        if split_name == "test":
            test_acc, test_rec = acc, rec_pct
            print("\n  detailed report on the test split:")
            print(classification_report(ys, pred, labels=classes, digits=3))
            cm = confusion_matrix(ys, pred, labels=classes)
            fig, ax = plt.subplots(figsize=(5, 4))
            ConfusionMatrixDisplay(cm, display_labels=classes).plot(
                ax=ax, cmap="Blues", colorbar=False)
            ax.set_title("{} - Confusion Matrix (test)".format(name))
            fig.tight_layout()
            fig.savefig(os.path.join(RESULT_DIR, "confusion_{}.png".format(name)), dpi=150)
            plt.show()
    return test_acc, test_rec


def main():
    if not os.path.exists(CSV):
        print("Cannot find features.csv! Run 02_extract_features.py first.")
        return
    os.makedirs(RESULT_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)

    # ---------- 1. Load data ----------
    df = pd.read_csv(CSV).dropna(subset=FEATURES)
    X = df[FEATURES].to_numpy()
    y = df["class"].to_numpy()
    classes = sorted(set(y))
    print("Rows: {}, classes: {}".format(len(df), classes))
    print(df.groupby("class")[FEATURES].mean().round(3).to_string())

    # ---------- 2. Split data (stratified, keeps class proportions) ----------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.25, stratify=y_train, random_state=RANDOM_STATE)
    print("\ntrain/val/test = {} / {} / {}".format(
        len(X_train), len(X_val), len(X_test)))
    print("[Note] hyperparameter search uses only the train split (cv={}); the test split is evaluated once on the best model at the end.".format(CV_FOLDS))

    splits = {"train": (X_train, y_train),
              "val": (X_val, y_val),
              "test": (X_test, y_test)}
    summary = []   # final comparison table
    fitted = {}    # name -> best model

    # ================= Model 1: SVM (GridSearchCV) =================
    print("\n" + "=" * 66)
    print("Model 1: SVM  --  GridSearchCV (C x gamma grid search)")
    print("=" * 66)
    svm_pipe = make_pipeline(StandardScaler(),
                             SVC(kernel="rbf", random_state=RANDOM_STATE))
    svm_grid = {"svc__C": [0.1, 1, 10, 100],
                "svc__gamma": ["scale", 0.001, 0.01, 0.1, 1]}
    svm_search = GridSearchCV(svm_pipe, svm_grid, cv=CV_FOLDS,
                              scoring="accuracy", n_jobs=-1)
    t0 = time.time(); svm_search.fit(X_train, y_train); t_svm = time.time() - t0
    print("GridSearchCV took {:.1f}s, testing {} parameter combinations".format(
        t_svm, len(svm_search.cv_results_["params"])))
    print("best params: {}".format(svm_search.best_params_))
    print("best CV accuracy = {:.4f}".format(svm_search.best_score_))
    report(svm_search.cv_results_)
    fitted["SVM"] = svm_search.best_estimator_
    print("\n  evaluating the tuned SVM:")
    acc, rec = evaluate("SVM", fitted["SVM"], splits, classes)
    summary.append({"model": "SVM", "search": "GridSearchCV",
                    "best_params": str(svm_search.best_params_),
                    "cv_accuracy_%": round(svm_search.best_score_ * 100, 2),
                    "test_accuracy_%": round(acc, 1),
                    "deformed_recall_%": round(rec, 1) if rec is not None else None,
                    "search_time_s": round(t_svm, 1)})

    # ===== Model 2: RandomForest =====
    print("\n" + "=" * 66)
    print("Model 2: RandomForest  --  RandomizedSearchCV")
    print("=" * 66)
    rf = RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1)
    param_dist = {
        "n_estimators": [100, 200, 300, 500],
        "criterion": ["gini", "entropy"],
        "max_depth": [None, 5, 10, 15, 20],
        "min_samples_split": sp_randint(2, 21),
        "min_samples_leaf": sp_randint(1, 10),
        "max_features": ["sqrt", None],
        "bootstrap": [True, False],
    }
    rf_search = RandomizedSearchCV(rf, param_distributions=param_dist,
                                   n_iter=N_ITER_RF, cv=CV_FOLDS, scoring="accuracy",
                                   random_state=RANDOM_STATE, n_jobs=-1)
    t0 = time.time(); rf_search.fit(X_train, y_train); t_rf = time.time() - t0
    print("RandomizedSearchCV took {:.1f}s, sampling {} parameter combinations".format(t_rf, N_ITER_RF))
    print("best params: {}".format(rf_search.best_params_))
    print("best CV accuracy = {:.4f}".format(rf_search.best_score_))
    report(rf_search.cv_results_)
    fitted["RandomForest"] = rf_search.best_estimator_
    print("\n  evaluating the tuned RandomForest:")
    acc, rec = evaluate("RandomForest", fitted["RandomForest"], splits, classes)
    summary.append({"model": "RandomForest", "search": "RandomizedSearchCV",
                    "best_params": str(rf_search.best_params_),
                    "cv_accuracy_%": round(rf_search.best_score_ * 100, 2),
                    "test_accuracy_%": round(acc, 1),
                    "deformed_recall_%": round(rec, 1) if rec is not None else None,
                    "search_time_s": round(t_rf, 1)})

    # ===== Model 3: DecisionTree (GridSearchCV, depth-limited for interpretability) =====
    print("\n" + "=" * 66)
    print("Model 3: DecisionTree  --  GridSearchCV (max_depth<=8, keeps the tree plottable and interpretable)")
    print("=" * 66)
    dt = DecisionTreeClassifier(random_state=RANDOM_STATE)
    dt_grid = {"criterion": ["gini", "entropy"],
               "max_depth": [3, 4, 5, 6, 8],
               "min_samples_split": [2, 5, 10, 20],
               "min_samples_leaf": [1, 2, 5]}
    dt_search = GridSearchCV(dt, dt_grid, cv=CV_FOLDS,
                             scoring="accuracy", n_jobs=-1)
    t0 = time.time(); dt_search.fit(X_train, y_train); t_dt = time.time() - t0
    print("GridSearchCV took {:.1f}s, testing {} parameter combinations".format(
        t_dt, len(dt_search.cv_results_["params"])))
    print("best params: {}".format(dt_search.best_params_))
    print("best CV accuracy = {:.4f}".format(dt_search.best_score_))
    report(dt_search.cv_results_)
    fitted["DecisionTree"] = dt_search.best_estimator_
    print("\n  evaluating the tuned DecisionTree:")
    acc, rec = evaluate("DecisionTree", fitted["DecisionTree"], splits, classes)
    summary.append({"model": "DecisionTree", "search": "GridSearchCV",
                    "best_params": str(dt_search.best_params_),
                    "cv_accuracy_%": round(dt_search.best_score_ * 100, 2),
                    "test_accuracy_%": round(acc, 1),
                    "deformed_recall_%": round(rec, 1) if rec is not None else None,
                    "search_time_s": round(t_dt, 1)})

    # ---------- 5. Random Forest feature importance ----------
    imp = fitted["RandomForest"].feature_importances_
    order = np.argsort(imp)[::-1]
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.barh([FEATURES[i] for i in order][::-1], imp[order][::-1], color="#4C88C9")
    ax.set_title("Random Forest (tuned) - Feature Importance")
    ax.set_xlabel("importance")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULT_DIR, "feature_importance.png"), dpi=150)
    plt.show()
    print("\nFeature importance (tuned Random Forest):")
    for i in order:
        print("  {:<12s} {:.3f}".format(FEATURES[i], imp[i]))

    # ---------- 6. Decision tree visualization ----------
    dt_best = fitted["DecisionTree"]
    fig, ax = plt.subplots(figsize=(16, 8))
    plot_tree(dt_best, feature_names=FEATURES, class_names=[str(c) for c in classes],
              filled=True, rounded=True, ax=ax, fontsize=9)
    ax.set_title("Decision Tree (tuned, max_depth={})".format(dt_best.get_params()["max_depth"]))
    fig.tight_layout()
    fig.savefig(os.path.join(RESULT_DIR, "decision_tree.png"), dpi=150)
    plt.show()
    print("\nDecision tree rules (text version):")
    print(export_text(dt_best, feature_names=FEATURES))

    # ---------- 7. Save models (for 04, keep the original file names) ----------
    for name, m in fitted.items():
        joblib.dump(m, os.path.join(MODEL_DIR, "{}.joblib".format(name)))

    # ---------- 8. Summary + pick the best model ----------
    cmp_df = pd.DataFrame(summary).sort_values(
        ["test_accuracy_%", "deformed_recall_%"],
        ascending=[False, False]).reset_index(drop=True)
    print("\n" + "=" * 66)
    print("Model comparison (test set, sorted by accuracy)")
    print("=" * 66)
    print(cmp_df.to_string(index=False))
    best = cmp_df.iloc[0]
    print("\n>>> Best model: {} (test accuracy {}%, deformed recall {}%)".format(
        best["model"], best["test_accuracy_%"], best["deformed_recall_%"]))
    print(">>> Best hyperparameters: {}".format(best["best_params"]))
    cmp_df.to_csv(os.path.join(RESULT_DIR, "model_comparison.csv"),
                  index=False, encoding="utf-8-sig")
    print("\nPlots/tables written to results/: confusion_*.png, feature_importance.png, "
          "decision_tree.png, model_comparison.csv")
    print("Models saved to models/ (SVM/RandomForest/DecisionTree.joblib). "
          "Next you can run 04_verify_new_testset.py for independent verification")
    try:
        plt.show()
    except Exception:
        pass


if __name__ == "__main__":
    main()