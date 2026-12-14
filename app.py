import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import os

st.set_page_config(
    page_title="Malaria Cell Classification",
    page_icon="🔬",
    layout="centered"
)

IMG_SIZE = 128
CLASS_NAMES = ['parasitized', 'uninfected']

@st.cache_resource
def load_models():
    cnn = tf.keras.models.load_model("best_model/malaria_cnn_model.keras")
    mobilenet = tf.keras.models.load_model("bad_model/malaria_mobilenetv2.keras")
    return cnn, mobilenet

def preprocess_image(image: Image.Image):
    image = image.convert("RGB")
    image = image.resize((IMG_SIZE, IMG_SIZE))
    img_array = np.array(image, dtype=np.float32) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

def predict(model, img_array):
    prob_uninfected = float(model.predict(img_array, verbose=0)[0][0])
    prob_parasitized = 1.0 - prob_uninfected
    if prob_uninfected >= 0.5:
        label = "Uninfected"
        confidence = prob_uninfected * 100
    else:
        label = "Parasitized"
        confidence = prob_parasitized * 100
    return label, confidence, prob_parasitized, prob_uninfected

st.title("🔬 Malaria Blood Cell Classifier")
st.write("Upload a blood smear cell image or select a sample image to classify it using **Custom CNN** and **MobileNetV2**.")

try:
    cnn_model, tl_model = load_models()
except Exception as e:
    st.error(f"Error loading models. Make sure 'best_model/malaria_cnn_model.keras' and 'bad_model/malaria_mobilenetv2.keras' exist.\n\nDetails: {e}")
    st.stop()

st.sidebar.header("Model & Input Settings")
model_choice = st.sidebar.radio(
    "Select Model:",
    ("Compare Both Models", "Custom CNN (95.97% Acc)", "MobileNetV2 (93.40% Acc)")
)

input_source = st.sidebar.radio(
    "Image Source:",
    ("Upload Image", "Use Sample Images")
)

selected_image = None

if input_source == "Upload Image":
    uploaded_file = st.file_uploader("Choose a cell image...", type=["png", "jpg", "jpeg"])
    if uploaded_file is not None:
        selected_image = Image.open(uploaded_file)
else:
    sample_dir = "sample_images"
    if os.path.exists(sample_dir) and len(os.listdir(sample_dir)) > 0:
        sample_files = sorted(os.listdir(sample_dir))
        chosen_sample = st.selectbox("Select a test sample:", sample_files)
        selected_image = Image.open(os.path.join(sample_dir, chosen_sample))
    else:
        st.warning("Folder 'sample_images' not found. Switch to 'Upload Image' or copy the folder next to app.py.")

if selected_image is not None:
    st.image(selected_image, caption="Input Blood Cell Image", width=250)
    processed_img = preprocess_image(selected_image)

    if st.button("Analyze Cell", type="primary"):
        st.divider()
        if model_choice == "Compare Both Models":
            col1, col2 = st.columns(2)

            with col1:
                st.subheader("Custom CNN")
                label, conf, p_par, p_uni = predict(cnn_model, processed_img)
                if label == "Parasitized":
                    st.error(f"**Prediction:** {label}")
                else:
                    st.success(f"**Prediction:** {label}")
                st.metric("Confidence", f"{conf:.2f}%")
                st.progress(int(conf))
                st.caption(f"Parasitized: {p_par*100:.2f}% | Uninfected: {p_uni*100:.2f}%")

            with col2:
                st.subheader("MobileNetV2")
                label, conf, p_par, p_uni = predict(tl_model, processed_img)
                if label == "Parasitized":
                    st.error(f"**Prediction:** {label}")
                else:
                    st.success(f"**Prediction:** {label}")
                st.metric("Confidence", f"{conf:.2f}%")
                st.progress(int(conf))
                st.caption(f"Parasitized: {p_par*100:.2f}% | Uninfected: {p_uni*100:.2f}%")
        else:
            active_model = cnn_model if "Custom CNN" in model_choice else tl_model
            label, conf, p_par, p_uni = predict(active_model, processed_img)
            if label == "Parasitized":
                st.error(f"**Prediction:** {label} (Malaria Detected)")
            else:
                st.success(f"**Prediction:** {label} (Healthy Cell)")
            st.metric("Confidence", f"{conf:.2f}%")
            st.progress(int(conf))
            st.write(f"**Class Probabilities:** Parasitized = `{p_par*100:.2f}%` | Uninfected = `{p_uni*100:.2f}%`")