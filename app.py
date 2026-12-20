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
    "normal": "正常",
    "elongated": "細長",
    "round": "偏圓",
    "deformed": "畸形",
}
LOGGER = logging.getLogger(__name__)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


def main():
    st.set_page_config(page_title="雞蛋形狀分類")
    st.title("雞蛋形狀分類")
    photo = st.file_uploader("上傳一張雞蛋照片", type=["jpg", "jpeg", "png"])
    if not st.button("開始分類", disabled=photo is None):
        return

    try:
        with st.spinner("正在分析照片…"):
            with TemporaryDirectory() as folder:
                suffix = Path(photo.name).suffix.lower()
                path = Path(folder) / f"egg{suffix}"
                path.write_bytes(photo.getbuffer())
                features = extract_features(str(path))

            if features is None:
                st.error("無法辨識雞蛋輪廓。請換一張雞蛋清楚、完整入鏡的照片。")
                return

            model = load_model()
            values = np.array([[features[name] for name in FEATURES]], dtype=float)
            prediction = model.predict(values)[0]
            probabilities = model.predict_proba(values)[0]
    except Exception:
        LOGGER.exception("Egg prediction failed")
        st.error("分類時發生錯誤。請稍後再試，或請管理者查看執行記錄。")
        return

    st.success(f"預測結果：{LABELS.get(prediction, prediction)}")
    if features.get("flag"):
        st.warning("辨識到的輪廓佔了大部分照片。換一張背景更清楚的照片可再確認結果。")

    st.subheader("各類別的預測機率")
    for label, probability in zip(model.classes_, probabilities):
        st.write(f"{LABELS.get(label, label)}：{probability:.1%}")


if __name__ == "__main__":
    main()
