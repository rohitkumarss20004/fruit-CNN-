import json
from pathlib import Path
import numpy as np
from PIL import Image
import streamlit as st
import tensorflow as tf

st.set_page_config(page_title="Fruit Classifier", page_icon="🍎")

MODEL_PATH = Path("artifacts/fruit_classifier.keras")
LABELS_PATH = Path("artifacts/labels.json")
IMG_SIZE = (224, 224)


@st.cache_resource
def load_model_and_labels():
    if not MODEL_PATH.exists() or not LABELS_PATH.exists():
        raise FileNotFoundError(
            "Missing artifacts/fruit_classifier.keras or artifacts/labels.json in the repository."
        )
    model = tf.keras.models.load_model(MODEL_PATH)
    with open(LABELS_PATH, "r", encoding="utf-8") as f:
        labels = json.load(f)

    model_classes = model.output_shape[-1]
    if model_classes != len(labels):
        raise ValueError(
            f"Shape mismatch: model outputs {model_classes} classes, "
            f"but labels.json has {len(labels)} labels ({labels})."
        )
    return model, labels


st.title("Fruit Image Classifier")
st.write("Upload one fruit image to get the predicted class and confidence scores.")

try:
    model, class_names = load_model_and_labels()
except Exception as exc:
    st.error(str(exc))
    st.stop()

uploaded_file = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png", "webp"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)

    resized = image.resize(IMG_SIZE)
    img_array = np.expand_dims(np.array(resized, dtype=np.float32), axis=0)
    preprocessed = tf.keras.applications.mobilenet_v2.preprocess_input(img_array)

    probs = model.predict(preprocessed, verbose=0)[0]
    top_idx = int(np.argmax(probs))

    st.subheader(f"Prediction: {class_names[top_idx]}")
    st.write(f"Confidence: {probs[top_idx] * 100:.2f}%")

    scores = {class_names[i]: float(probs[i]) for i in range(len(class_names))}
    st.bar_chart(scores)
