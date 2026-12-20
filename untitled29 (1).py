from pathlib import Path
import numpy as np
from PIL import Image
import streamlit as st
import tensorflow as tf

st.set_page_config(page_title="Fruit Classifier", page_icon="🍎", layout="centered")
st.title("🍎 Fruit Classifier")
st.write("Upload a fruit image to predict its class.")

BASE_DIR = Path(__file__).resolve().parent

# Prefer root-level fruit_classifier.keras first, then fallback locations
MODEL_PATHS = [
    BASE_DIR / "fruit_classifier.keras",
    BASE_DIR / "artifacts" / "fruit_classifier.keras",
    BASE_DIR / "fruit_cnn_model.keras",
    BASE_DIR / "artifacts" / "fruit_cnn_model.keras",
]

# Update these labels to match your training dataset order
CLASS_NAMES = [
    "Apple",
    "Banana",
    "Orange",
    "Mango",
    "Grapes",
]


def is_git_lfs_pointer(file_path: Path) -> bool:
    try:
        if file_path.stat().st_size < 1024:
            header = file_path.read_text(encoding="utf-8", errors="ignore")
            return "git-lfs.github.com/spec" in header
    except OSError:
        return False
    return False


@st.cache_resource
def load_fruit_model():
    found_files = []
    for candidate in MODEL_PATHS:
        if candidate.exists() and candidate.is_file():
            if is_git_lfs_pointer(candidate):
                return None, None, f"Git LFS pointer detected instead of real weights: {candidate.name}"
            found_files.append(candidate)

    for path in found_files:
        try:
            model = tf.keras.models.load_model(str(path), compile=False)
            return model, str(path), None
        except Exception as exc:
            last_error = f"{path.name}: {exc}"

    if found_files:
        return None, None, last_error
    return None, None, "No .keras model file found in root or artifacts/."


model, loaded_path, error_msg = load_fruit_model()

if model is None:
    st.error("Could not load the Keras model.")
    if error_msg:
        st.code(error_msg)
    st.info(
        "Check that `fruit_classifier.keras` is in your GitHub repository root "
        "and is a real binary `.keras` file (not a Git LFS text pointer or `.gitignore`d file)."
    )
    st.stop()

st.caption(f"Loaded model from: `{Path(loaded_path).relative_to(BASE_DIR)}`")

uploaded_file = st.file_uploader("Choose a fruit image", type=["jpg", "jpeg", "png", "webp"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)

    input_shape = getattr(model, "input_shape", None)
    if isinstance(input_shape, list):
        input_shape = input_shape[0]

    height = input_shape[1] if input_shape and len(input_shape) >= 4 and input_shape[1] else 224
    width = input_shape[2] if input_shape and len(input_shape) >= 4 and input_shape[2] else 224

    resized = image.resize((int(width), int(height)))
    img_array = np.asarray(resized, dtype=np.float32) / 255.0
    batch = np.expand_dims(img_array, axis=0)

    try:
        predictions = model.predict(batch, verbose=0)
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")
        st.stop()

    raw_scores = np.asarray(predictions[0], dtype=np.float32)
    # Apply softmax only if outputs don't already look like probabilities
    if raw_scores.ndim == 0:
        probs = np.array([float(raw_scores)])
    elif np.any(raw_scores < 0) or not np.isclose(np.sum(raw_scores), 1.0, atol=1e-2):
        probs = tf.nn.softmax(raw_scores).numpy()
    else:
        probs = raw_scores

    top_idx = int(np.argmax(probs))
    label = CLASS_NAMES[top_idx] if top_idx < len(CLASS_NAMES) else f"Class {top_idx}"
    confidence = float(probs[top_idx]) * 100.0

    st.success(f"Prediction: **{label}** ({confidence:.2f}%)")
