import os

import joblib
import pandas as pd
import streamlit as st

from train import main as train_model

st.set_page_config(page_title="Wine Quality Predictor", page_icon="🍷")


@st.cache_resource
def load_bundle():
    if not os.path.exists("model.joblib"):
        train_model()  # first run: download the data, train and save the model
    return joblib.load("model.joblib")


bundle = load_bundle()
model, medians, ranges = bundle["model"], bundle["medians"], bundle["ranges"]

st.title("🍷 Red Wine Quality Predictor")
st.write("Set the chemical measurements of a red wine and the model predicts the score (0-10) "
         "that wine tasters would give it.")

values = {}
columns = st.columns(2)
for i, (name, (low, high)) in enumerate(ranges.items()):
    step = float(round((high - low) / 200, 4)) or 0.01
    values[name] = columns[i % 2].slider(name.capitalize(), float(low), float(high), float(medians[name]), step,
                                         format="%.3f" if high < 5 else "%.1f")

score = float(model.predict(pd.DataFrame([values]))[0])
average = bundle["mean_quality"]
st.metric("Predicted quality score", f"{score:.1f} / 10", delta=f"{score - average:+.1f} vs the average wine ({average:.1f})")
st.progress(min(max(score / 10, 0.0), 1.0))
st.caption("Typical error is about half a point. The model explains less than half of the differences "
           "between wines, so tasters' opinions matter as much as the chemistry.")

st.subheader("What the model pays most attention to")
importance = pd.Series(bundle["importance"]).sort_values()
st.bar_chart(importance.tail(6), horizontal=True)
st.caption("Based on 1,359 different red wines (Portuguese 'Vinho Verde'). A learning project.")
