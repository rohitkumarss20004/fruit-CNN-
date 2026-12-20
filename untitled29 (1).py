import os
import numpy as np
import streamlit as st
from PIL import Image
from tensorflow.keras.models import load_model

st.set_page_config(page_title="Fruit CNN Classifier", page_icon="🍎")

st.title("🍎 Fruit CNN Classifier")
st.write("Upload a fruit image to classify it as **Apple**, **Banana**, **Orange**, or **Strawberry**.")

CLASS_NAMES = ["Apple", "Banana", "Orange", "Strawberry"]
IMG_SIZE = (128, 128)  # ਆਪਣੇ ਮਾਡਲ ਦੇ ਟ੍ਰੇਨਿੰਗ ਸਾਈਜ਼ ਮੁਤਾਬਕ ਬਦਲ ਸਕਦੇ ਹੋ (ਜਿਵੇਂ 224, 224)

# ਰਿਪੋਜ਼ਟਰੀ ਵਿੱਚ ਮੌਜੂਦ ਮਾਡਲ ਫ਼ਾਈਲ ਦੇ ਸੰਭਾਵਿਤ ਨਾਮ
MODEL_CANDIDATES = [
    "fruit_cnn_model.keras",
    "fruit_cnn_model.h5",
    "model.keras",
    "model.h5",
]


@st.cache_resource
def load_fruit_model():
    for path in MODEL_CANDIDATES:
        if os.path.exists(path):
            return load_model(path), path
    return None, None


model, model_path = load_fruit_model()

if model is None:
    st.error(
        "Model file (.keras or .h5) not found in the GitHub repository. "
        "Please upload your trained model file (e.g. fruit_cnn_model.h5) to the root folder."
    )
    st.stop()

st.caption(f"Loaded model: `{model_path}`")

uploaded_file = st.file_uploader(
    "Choose an image...",
    type=["jpg", "jpeg", "png", "webp"],
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)

    # Preprocess image to match CNN input shape (1, H, W, 3)
    resized = image.resize(IMG_SIZE)
    img_array = np.array(resized, dtype=np.float32) / 255.0
    input_batch = np.expand_dims(img_array, axis=0)

    try:
        predictions = model.predict(input_batch, verbose=0)
        probs = np.array(predictions[0], dtype=np.float32)

        # ਜੇ ਮਾਡਲ ਦਾ ਆਊਟਪੁੱਟ ਪਹਿਲਾਂ ਹੀ softmax ਨਹੀਂ ਹੈ ਤਾਂ ਸੁਰੱਖਿਅਤ normalized scores
        if probs.ndim == 0 or len(probs) != len(CLASS_NAMES):
            st.error(
                f"Output shape mismatch: expected {len(CLASS_NAMES)} classes, got {probs.shape}."
            )
            st.stop()

        if np.any(probs < 0) or not np.isclose(np.sum(probs), 1.0, atol=1e-2):
            exp_p = np.exp(probs - np.max(probs))
            probs = exp_p / np.sum(exp_p)

        top_idx = int(np.argmax(probs))
        predicted_label = CLASS_NAMES[top_idx]
        confidence = float(probs[top_idx]) * 100.0

        st.success(f"Prediction: **{predicted_label}** ({confidence:.2f}% confidence)")

        st.subheader("Class Probabilities")
        prob_dict = {CLASS_NAMES[i]: float(probs[i]) for i in range(len(CLASS_NAMES))}
        st.bar_chart(prob_dict)

    except Exception as exc:
        st.error(f"Prediction failed: {exc}")
