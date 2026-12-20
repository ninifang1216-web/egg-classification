from pathlib import Path
from tempfile import TemporaryDirectory
import logging

import cv2
import joblib
import matplotlib

matplotlib.use("Agg")  # headless rendering: no GUI window needed on the server
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from egg_vision import draw_preview, extract_features, safe_imread


MODEL_PATH = Path(__file__).resolve().parent / "models" / "RandomForest.joblib"
FEATURES = ("si", "circularity", "solidity", "symmetry")
LABELS = {
    "normal": "normal",
    "elongated": "elongated",
    "round": "round",
    "deformed": "deformed",
}
LOGGER = logging.getLogger(__name__)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


def render_result_figure(img, feats, prediction, classes, probabilities):
    """Result visualization, same layout as 05_predict_single.py:
    left = photo with contour/box and feature values, right = per-class probability bars."""
    vis = draw_preview(img, feats)
    confidence = float(probabilities[list(classes).index(prediction)]) * 100

    fig = plt.figure(figsize=(12, 5.5))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1.0])

    ax_img = fig.add_subplot(gs[0])
    ax_img.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
    ax_img.set_title("Prediction: {}  (confidence {:.1f}%)".format(prediction, confidence),
                     fontsize=15, fontweight="bold")
    ax_img.axis("off")
    fig.text(0.06, 0.04,
             "SI={:.1f}   circularity={:.3f}   solidity={:.3f}   symmetry={:.3f}".format(
                 feats["si"], feats["circularity"], feats["solidity"], feats["symmetry"]),
             fontsize=10, family="monospace")

    ax_bar = fig.add_subplot(gs[1])
    colors = ["#4C88C9" if c != prediction else "#2CA02C" for c in classes]
    order = np.argsort(probabilities)                # draw smallest at the bottom
    ax_bar.barh([classes[i] for i in order],
                [probabilities[i] * 100 for i in order],
                color=[colors[i] for i in order])
    ax_bar.set_xlim(0, 100)
    ax_bar.set_xlabel("probability (%)")
    ax_bar.set_title("Per-class probabilities (RandomForest)")
    for i in range(len(classes)):
        ypos = list(order).index(i)
        ax_bar.text(probabilities[i] * 100 + 1.5, ypos, "{:.1f}%".format(probabilities[i] * 100),
                    va="center", fontsize=9)

    fig.tight_layout(rect=(0, 0.07, 1, 1))
    return fig


def main():
    st.set_page_config(page_title="Egg Shape Classification")
    st.title("Egg Shape Classification")
    photo = st.file_uploader("Upload an egg photo", type=["jpg", "jpeg", "png"])
    if not st.button("Start Classification", disabled=photo is None):
        return

    try:
        with st.spinner("Analyzing photo..."):
            with TemporaryDirectory() as folder:
                suffix = Path(photo.name).suffix.lower()
                path = Path(folder) / f"egg{suffix}"
                path.write_bytes(photo.getbuffer())
                features = extract_features(str(path))
                img = safe_imread(str(path)) if features is not None else None

            if features is None:
                st.error("Unable to detect egg outline. Please try another photo with the egg clearly and fully in frame.")
                return

            model = load_model()
            values = np.array([[features[name] for name in FEATURES]], dtype=float)
            prediction = model.predict(values)[0]
            probabilities = model.predict_proba(values)[0]
    except Exception:
        LOGGER.exception("Egg prediction failed")
        st.error("An error occurred during classification. Please try again later, or ask an administrator to check the logs.")
        return

    st.success(f"Prediction Result：{LABELS.get(prediction, prediction)}")
    if features.get("flag"):
        st.warning("The detected outline covers most of the photo. Try a photo with a clearer background to confirm the result.")

    if img is not None:
        fig = render_result_figure(img, features, prediction, model.classes_, probabilities)
        st.pyplot(fig)  # width defaults to "stretch": fills the container
        plt.close(fig)

    st.subheader("Predicted Probabilities by Class")
    for label, probability in zip(model.classes_, probabilities):
        st.write(f"{LABELS.get(label, label)}：{probability:.1%}")


if __name__ == "__main__":
    main()
