import os

import joblib
import pandas as pd
import streamlit as st

from train import main as train_model

st.set_page_config(page_title="Titanic Survival Predictor", page_icon="🚢")


@st.cache_resource
def load_model():
    if not os.path.exists("model.joblib"):
        train_model()  # first run: train and save the model
    return joblib.load("model.joblib")


st.title("🚢 Titanic Survival Predictor")
st.write("Describe a passenger and the model estimates their chance of surviving the 1912 sinking.")

col1, col2 = st.columns(2)
with col1:
    sex = st.radio("Sex", ["female", "male"], horizontal=True)
    age = st.slider("Age", 1, 80, 30)
    pclass = st.selectbox("Ticket class", [1, 2, 3], index=2, format_func=lambda c: {1: "1st", 2: "2nd", 3: "3rd"}[c])
with col2:
    sibsp = st.number_input("Siblings / spouses aboard", 0, 8, 0)
    parch = st.number_input("Parents / children aboard", 0, 6, 0)
    # the slider starts at a typical fare for the chosen class (and resets when the class changes)
    typical_fare = {1: 60, 2: 15, 3: 8}[pclass]
    fare = st.slider("Ticket fare (£)", 0, 300, typical_fare, key=f"fare_{pclass}")
embarked = st.selectbox("Port of embarkation", ["S", "C", "Q"],
                        format_func=lambda p: {"S": "Southampton", "C": "Cherbourg", "Q": "Queenstown"}[p])

row = pd.DataFrame([{"age": age, "sibsp": sibsp, "parch": parch, "fare": fare,
                     "pclass": pclass, "sex": sex, "embarked": embarked}])
chance = load_model().predict_proba(row)[0][1]

st.metric("Estimated chance of survival", f"{chance:.0%}")
st.progress(float(chance))
st.caption("Based on 891 passengers. Survival depended strongly on sex, ticket class and age. "
           "A learning project, not a historical judgement of any person.")
