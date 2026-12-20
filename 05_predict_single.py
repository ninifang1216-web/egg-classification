# -*- coding: utf-8 -*-
"""
05_predict_single.py -- Demo: give ONE egg image -> predict its class
================================================================================
How to use:
  1) Press F5 in Spyder (or run it) -> a file-picker window opens ->
     choose any egg photo -> the program shows the prediction.
  2) Or pass the path from the command line:
         python 05_predict_single.py path\to\image.jpg

What it does:
  rembg(U2-Net) background removal -> extract the 4 features
  (si, circularity, solidity, symmetry) -> RandomForest predicts the class.

Output:
  Console: the 4 extracted features + predicted class + per-class probabilities.
  Figure : left = the image with the detected contour and the prediction;
           right = per-class probability bars.

Note: the model used here is models/RandomForest.joblib, the best model
      from 03_train_and_evaluate.py (test accuracy 83.4%).
"""
import os
import sys

import cv2
import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from egg_vision import draw_preview, extract_features, safe_imread

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
MODEL_FILE = "RandomForest.joblib"          # best model from step 03
FEATURES = ["si", "circularity", "solidity", "symmetry"]


def choose_image():
    """1) command-line argument, 2) file-picker dialog, 3) typed path."""
    if len(sys.argv) > 1:
        return sys.argv[1]
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)   # keep the dialog on top
        path = filedialog.askopenfilename(
            title="Choose an egg image",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp"),
                       ("All files", "*.*")])
        root.destroy()
        return path
    except Exception as e:
        print("[Notice] cannot open the file picker ({}).".format(e))
        return input("Please paste the image path and press Enter: ").strip().strip('"')


def main():
    path = choose_image()
    if not path:
        print("No image chosen. Bye.")
        return
    if not os.path.isfile(path):
        print("Cannot find the file: {}".format(path))
        return

    model_path = os.path.join(MODEL_DIR, MODEL_FILE)
    if not os.path.exists(model_path):
        print("Cannot find {}. Run 03_train_and_evaluate.py first.".format(MODEL_FILE))
        return

    # ---- 1) extract features from this single image ----
    print("\nAnalyzing: {}".format(path))
    feats = extract_features(path)           # rembg segmentation + 4 features
    if feats is None:
        print("[Failed] cannot extract an egg from this image "
              "(segmentation failed, or the egg is too small).")
        return

    # ---- 2) load the model and predict ----
    model = joblib.load(model_path)
    X = np.array([[feats[k] for k in FEATURES]], dtype=float)
    pred = model.predict(X)[0]
    proba = model.predict_proba(X)[0]
    classes = list(model.classes_)
    conf = float(proba[classes.index(pred)]) * 100

    # ---- 3) console report ----
    print("=" * 62)
    print("Image:      {}".format(path))
    print("=" * 62)
    print("Extracted features:")
    for k in FEATURES:
        print("  {:<12s} = {:.3f}".format(k, feats[k]))
    print("\n>>> Prediction: {}   (confidence {:.1f}%)".format(pred, conf))
    print("Per-class probabilities:")
    for c, p in sorted(zip(classes, proba), key=lambda t: -t[1]):
        mark = "  <-- predicted" if c == pred else ""
        print("  {:<12s} {:6.1f}%{}".format(c, p * 100, mark))

    # ---- 4) figure ----
    vis = draw_preview(safe_imread(path), feats)   # green contour + blue box
    fig = plt.figure(figsize=(12, 5.5))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1.0])

    ax_img = fig.add_subplot(gs[0])
    ax_img.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
    ax_img.set_title("Prediction: {}  (confidence {:.1f}%)".format(pred, conf),
                     fontsize=15, fontweight="bold")
    ax_img.axis("off")
    fig.text(0.06, 0.04,
             "SI={:.1f}   circularity={:.3f}   solidity={:.3f}   symmetry={:.3f}".format(
                 feats["si"], feats["circularity"], feats["solidity"], feats["symmetry"]),
             fontsize=10, family="monospace")

    ax_bar = fig.add_subplot(gs[1])
    colors = ["#4C88C9" if c != pred else "#2CA02C" for c in classes]
    order = np.argsort(proba)                # draw smallest at the bottom
    ax_bar.barh([classes[i] for i in order],
                [proba[i] * 100 for i in order],
                color=[colors[i] for i in order])
    ax_bar.set_xlim(0, 100)
    ax_bar.set_xlabel("probability (%)")
    ax_bar.set_title("Per-class probabilities (RandomForest)")
    for i, c in enumerate(classes):
        ypos = list(order).index(i)
        ax_bar.text(proba[i] * 100 + 1.5, ypos, "{:.1f}%".format(proba[i] * 100),
                    va="center", fontsize=9)

    fig.tight_layout(rect=(0, 0.07, 1, 1))
    plt.show()


if __name__ == "__main__":
    main()