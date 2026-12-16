import os

import joblib
import streamlit as st

from train import main as train_model

st.set_page_config(page_title="Spam Detector", page_icon="📩")


@st.cache_resource
def load_model():
    if not os.path.exists("model.joblib"):
        train_model()  # first run: train and save the model
    return joblib.load("model.joblib")


st.title("📩 Spam Message Detector")
st.write("Paste an SMS message and the model will say if it looks like spam.")

examples = {
    "Spam example": "Congratulations! You won a free prize. Call now to claim your reward.",
    "Normal example": "Are we still meeting for lunch today?",
}
choice = st.radio("Try an example or type your own:", ["Your own", *examples], horizontal=True)
text = st.text_area("Message", value=examples.get(choice, ""), height=120)

if st.button("Check message") and text.strip():
    spam_probability = load_model().predict_proba([text])[0][1]
    if spam_probability >= 0.5:
        st.error(f"Likely SPAM ({spam_probability:.0%} confidence)")
    else:
        st.success(f"Looks normal ({1 - spam_probability:.0%} confidence)")
    st.progress(float(spam_probability), text=f"Spam score: {spam_probability:.0%}")

st.caption("Trained on the SMS Spam Collection. A learning project, not a production filter.")
