import os

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

from train import CLASSES, load, main as train_model

st.set_page_config(page_title="Fashion Classifier", page_icon="👕")


@st.cache_resource
def load_model():
    if not os.path.exists("model.joblib"):
        with st.spinner("First run: downloading data and training (about a minute)..."):
            train_model()
    return joblib.load("model.joblib")


@st.cache_data
def test_set():
    return load("t10k")


def preprocess(image, invert):
    """Turn any picture into a 28x28 grayscale image like the training data."""
    gray = ImageOps.fit(image.convert("L"), (28, 28))
    if invert:  # training images are light items on a dark background
        gray = ImageOps.invert(gray)
    gray = ImageOps.autocontrast(gray)
    return np.asarray(gray, dtype=np.float64).reshape(1, 784) / 255.0


def show_prediction(pixels):
    probs = load_model().predict_proba(pixels)[0]
    best = int(probs.argmax())
    st.success(f"Prediction: **{CLASSES[best]}** ({probs[best]:.0%} confidence)")
    st.bar_chart(pd.DataFrame({"probability": probs}, index=CLASSES))
    return best


st.title("👕 Fashion Image Classifier")
st.write("A neural network that recognises 10 kinds of clothing, shoes and bags in small grayscale pictures.")

tab1, tab2 = st.tabs(["Random test image", "Upload your own"])

with tab1:
    if st.button("Pick a random image") or "index" not in st.session_state:
        st.session_state.index = int(np.random.randint(10_000))
    images, labels = test_set()
    i = st.session_state.index
    st.image(images[i].reshape(28, 28), width=200, clamp=True)
    best = show_prediction(images[i:i + 1])
    st.write(f"Actual label: **{CLASSES[labels[i]]}** {'✅' if best == labels[i] else '❌'}")

with tab2:
    st.write("Use a clear photo of one item on a plain background.")
    upload = st.file_uploader("Image", type=["png", "jpg", "jpeg"])
    invert = st.checkbox("Invert colours (try this if the item is dark on a light background)", value=True)
    if upload is not None:
        pixels = preprocess(Image.open(upload), invert)
        st.image(pixels.reshape(28, 28), caption="What the model sees (28x28)", width=200, clamp=True)
        show_prediction(pixels)
        st.caption("Real photos look different from the training images, so expect more mistakes here.")

st.caption("Trained on Fashion-MNIST (60,000 images). A learning project.")
