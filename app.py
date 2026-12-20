from pathlib import Path
from tempfile import TemporaryDirectory
import logging

import joblib
import numpy as np
import streamlit as st

from egg_vision import extract_features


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


def main():
    st.set_page_config(page_title="Egg Shape Classification")
    st.title("Egg Shape Classification")
    photo = st.file_uploader("upload an egg image", type=["jpg", "jpeg", "png"])
    if not st.button("Start", disabled=photo is None):
        return

    try:
        with st.spinner("Analyzing photo..."):
            with TemporaryDirectory() as folder:
                suffix = Path(photo.name).suffix.lower()
                path = Path(folder) / f"egg{suffix}"
                path.write_bytes(photo.getbuffer())
                features = extract_features(str(path))

            if features is None:
                st.error("Unable to detect egg outline. Please try another photo with the egg clearly and fully in frame.。")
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

    st.subheader("Predicted Probabilities by Class")
    for label, probability in zip(model.classes_, probabilities):
        st.write(f"{LABELS.get(label, label)}：{probability:.1%}")


if __name__ == "__main__":
    main()
