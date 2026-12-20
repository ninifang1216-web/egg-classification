# -*- coding: utf-8 -*-
"""
02_extract_features.py -- Step 2: batch feature extraction
================================================

"""
import glob
import os

import cv2
import numpy as np
import pandas as pd

from egg_vision import draw_preview, extract_features, safe_imread

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
PREVIEW_DIR = os.path.join(BASE_DIR, "preview")
OUT_CSV = os.path.join(BASE_DIR, "features.csv")
EXTS = (".jpg", ".jpeg", ".png", ".bmp")

# The four classes
EXPECTED = ["normal", "elongated", "round", "deformed"]

# Segmentation method: "rembg" = U2-Net (default, robust on complex backgrounds); "otsu" = legacy Otsu
SEGMENT = "rembg"


def main():
    if not os.path.isdir(DATA_DIR):
        print("Cannot find the data/ folder! Run 01_make_sample_data.py first,")
        print("or create data/normal, data/elongated, data/round, data/deformed and put photos in them.")
        return

    os.makedirs(PREVIEW_DIR, exist_ok=True)
    classes = sorted(
        d for d in os.listdir(DATA_DIR)
        if os.path.isdir(os.path.join(DATA_DIR, d))
    )
    extra = [c for c in classes if c not in EXPECTED]
    if extra:
        print("[Notice] unexpected class folders found: ", extra)

    rows = []
    skipped = []
    flagged = []
    for cls in classes:
        folder = os.path.join(DATA_DIR, cls)
        files = [f for f in sorted(glob.glob(os.path.join(folder, "*")))
                 if f.lower().endswith(EXTS)]
        print("\n--- Processing class [{}]: {} images ---".format(cls, len(files)))
        for i, f in enumerate(files, 1):
            if i % 50 == 0 or i == len(files):
                print("  [progress] {}/{}".format(i, len(files)), flush=True)
            feats = extract_features(f, segment=SEGMENT)
            if feats is None:
                print("  [skip] cannot analyze or egg too small: ", os.path.basename(f))
                skipped.append(f)
                continue
            rows.append({
                "class": cls,
                "file": os.path.relpath(f, BASE_DIR).replace("\\", "/"),
                "si": feats["si"],
                "circularity": feats["circularity"],
                "solidity": feats["solidity"],
                "symmetry": feats["symmetry"],
                "length": feats["length"],
                "width": feats["width"],
                "area": feats["area"],
                "perimeter": feats["perimeter"],
                "flag": feats.get("flag", ""),
            })
            if feats.get("flag"):
                flagged.append((os.path.relpath(f, BASE_DIR), feats["flag"]))

            img = safe_imread(f)
            vis = draw_preview(img, feats, label=cls)
            ok, buf = cv2.imencode(".jpg", vis)
            with open(os.path.join(PREVIEW_DIR,
                                   os.path.splitext(os.path.basename(f))[0] + ".jpg"), "wb") as fh:
                fh.write(buf.tobytes())

    if not rows:
        print("\nNo images were successfully extracted. Please check the contents of data/.")
        return

    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

    print("\n" + "=" * 62)
    print("Wrote features.csv: {} rows ({} skipped)".format(len(rows), len(skipped)))
    print("=" * 62)
    cols = ["si", "circularity", "solidity", "symmetry"]
    summary = df.groupby("class")[cols].agg(["mean", "std"]).round(3)
    print("\nPer-class feature statistics (mean +/- std):")
    print(summary.to_string())

    # Simple sanity check: SI should fall between 40 and 100 (width cannot be much longer than length)
    bad = df[(df["si"] < 40) | (df["si"] > 100)]
    if len(bad):
        print("\n[Warning] the following images have SI outside a reasonable range; open preview/ to check:")
        for _, r in bad.iterrows():
            print("   SI={:.1f}  {}".format(r["si"], r["file"]))
    else:
        print("\nAll images have SI within a reasonable range (40~100).")

    if flagged:
        print("\n[Warning] background removal may have failed for the following images; "
              "open preview/ to check, and reshoot or change the background if needed:")
        for f, msg in flagged:
            print("   {}  <- {}".format(f, msg))

    print("\nNext step: run 03_train_and_evaluate.py to train the models")


if __name__ == "__main__":
    main()