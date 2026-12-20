from pathlib import Path
import numpy as np
from PIL import Image
import streamlit as st
import tensorflow as tf

st.set_page_config(page_title="Fruit Classifier", page_icon="🍎", layout="centered")
st.title("🍎 Fruit Classifier")
st.write("Upload a fruit image to predict its class.")

BASE_DIR = Path(__file__).resolve().parent
MODEL_CANDIDATES = [
    BASE_DIR / "artifacts" / "fruit_classifier.keras",
    BASE_DIR / "artifacts" / "fruit_cnn_model.keras",
    BASE_DIR / "fruit_classifier.keras",
    BASE_DIR / "fruit_cnn_model.keras",
]

CLASS_NAMES = [
    "Apple",
    "Banana",
    "Orange",
    "Mango",
    "Grapes",
]

@st.cache_resource
def load_model():
    for path in MODEL_CANDIDATES:
        if path.exists():
            return tf.keras.models.load_model(path), str(path)
    return None, None

model, model_path = load_model()

if model is None:
    st.error("Model file not found in the repository.")
    st.write("Checked paths:")
    for p in MODEL_CANDIDATES:
        st.code(str(p))
    st.info(
        "Make sure your `.keras` file is committed to GitHub (not ignored by `.gitignore` "
        "or broken Git LFS pointer) and matches the exact lowercase filename."
    )
    st.stop()

st.caption(f"Loaded model: `{Path(model_path).name}`")

uploaded_file = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png", "webp"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)

    input_shape = model.input_shape
    img_height = input_shape[1] if input_shape and input_shape[1] else 224
    img_width = input_shape[2] if input_shape and input_shape[2] else 224

    resized = image.resize((img_width, img_height))
    arr = np.array(resized, dtype=np.float32) / 255.0
    batch = np.expand_dims(arr, axis=0)

    preds = model.predict(batch, verbose=0)
    probs = tf.nn.softmax(preds[0]).numpy() if preds.ndim == 2 else preds[0]

    top_idx = int(np.argmax(probs))
    label = CLASS_NAMES[top_idx] if top_idx < len(CLASS_NAMES) else f"Class {top_idx}"
    confidence = float(probs[top_idx]) * 100.0

    st.success(f"Prediction: **{label}** ({confidence:.2f}% confidence)")
