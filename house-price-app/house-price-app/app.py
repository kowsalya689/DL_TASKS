import os

import joblib
import pandas as pd
import streamlit as st

from train import main as train_model

st.set_page_config(page_title="House Price Predictor", page_icon="🏠")


@st.cache_resource
def load():
    if not os.path.exists("model.joblib"):
        train_model()  # first run: train and save the model
    return joblib.load("model.joblib")


bundle = load()
model, m = bundle["model"], bundle["medians"]

st.title("🏠 California House Price Predictor")
st.write("Describe a neighbourhood and the model estimates the median house value there.")

col1, col2 = st.columns(2)
with col1:
    income = st.slider("Median income (in $10,000s)", 0.5, 15.0, float(round(m["median_income"], 1)), 0.1)
    age = st.slider("Median house age (years)", 1, 52, int(m["housing_median_age"]))
    rooms = st.slider("Total rooms in the area", 100, 10000, int(m["total_rooms"]), 100)
with col2:
    population = st.slider("Population", 100, 10000, int(m["population"]), 100)
    households = st.slider("Households", 50, 3000, int(m["households"]), 50)
    ocean = st.selectbox("Ocean proximity", ["<1H OCEAN", "INLAND", "NEAR OCEAN", "NEAR BAY", "ISLAND"])

region = st.selectbox("Region", ["Los Angeles", "San Francisco Bay Area", "San Diego", "Central Valley"])
lat_lon = {"Los Angeles": (34.05, -118.25), "San Francisco Bay Area": (37.77, -122.42),
           "San Diego": (32.72, -117.16), "Central Valley": (36.75, -119.77)}[region]

row = pd.DataFrame([{
    "longitude": lat_lon[1], "latitude": lat_lon[0], "housing_median_age": age,
    "total_rooms": rooms, "total_bedrooms": rooms * 0.2, "population": population,
    "households": households, "median_income": income, "ocean_proximity": ocean,
}])

price = model.predict(row)[0]
st.metric("Estimated median house value", f"${price:,.0f}")
st.caption("Trained on 1990 census data, so prices are far below today's market. "
           "A learning project, not financial advice.")
