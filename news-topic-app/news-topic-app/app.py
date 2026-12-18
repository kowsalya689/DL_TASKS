import os

import joblib
import pandas as pd
import streamlit as st

from train import TOPICS, main as train_model

st.set_page_config(page_title="News Topic Classifier", page_icon="📰")


@st.cache_resource
def load_model():
    if not os.path.exists("model.joblib"):
        with st.spinner("First run: training the model (about a minute)..."):
            train_model()
    return joblib.load("model.joblib")


st.title("📰 News Topic Classifier")
st.write("Paste a news headline or article and the model predicts its topic.")

examples = {
    "Sports": "The team won the championship final after a late goal in extra time.",
    "Business": "Company shares fell sharply after weak quarterly profit and lower sales.",
    "Sci/Tech": "Researchers unveil a new smartphone chip that makes apps run faster.",
    "World": "Leaders meet to discuss a ceasefire and aid for the region.",
}
choice = st.radio("Try an example or type your own:", ["Your own", *examples], horizontal=True)
text = st.text_area("News text", value=examples.get(choice, ""), height=120)

if st.button("Classify") and text.strip():
    probs = load_model().predict_proba([text])[0]
    best = int(probs.argmax())
    st.success(f"Predicted topic: **{TOPICS[best]}** ({probs[best]:.0%} confidence)")
    st.bar_chart(pd.DataFrame({"probability": probs}, index=TOPICS))

st.caption("Trained on the AG News dataset (4 topics, English). A learning project.")
