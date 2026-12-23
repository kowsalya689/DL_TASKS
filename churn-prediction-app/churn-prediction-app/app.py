import os

import joblib
import pandas as pd
import streamlit as st

from train import THRESHOLD, main as train_model

st.set_page_config(page_title="Churn Predictor", page_icon="📉")


@st.cache_resource
def load_model():
    if not os.path.exists("model.joblib"):
        train_model()  # first run: train and save the model
    return joblib.load("model.joblib")


def reasons(model, row, top=6):
    """What pushed this customer's risk up or down (each feature's weight x its value)."""
    prepare, classifier = model[0], model[-1]
    values = prepare.transform(row)[0]
    names = [n.split("__", 1)[1].replace("_", " = ", 1) for n in prepare.get_feature_names_out()]
    effect = pd.Series(classifier.coef_[0] * values, index=names)
    effect = effect[effect.abs() > 0.05]
    return effect.reindex(effect.abs().sort_values(ascending=False).index)[:top].sort_values()


st.title("📉 Customer Churn Predictor")
st.write("A telecom company wants to know which customers are likely to leave. "
         "Describe a customer and the model estimates their chance of churning.")

col1, col2 = st.columns(2)
with col1:
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    tenure = st.slider("Months as a customer", 0, 72, 12)
    monthly = st.slider("Monthly charges ($)", 18, 120, 70)
    internet = st.selectbox("Internet service", ["Fiber optic", "DSL", "No"])
    payment = st.selectbox("Payment method", ["Electronic check", "Mailed check",
                                              "Bank transfer (automatic)", "Credit card (automatic)"])
with col2:
    paperless = st.radio("Paperless billing", ["Yes", "No"], horizontal=True)
    support = st.radio("Tech support", ["No", "Yes", "No internet service"], horizontal=True)
    security = st.radio("Online security", ["No", "Yes", "No internet service"], horizontal=True)
    senior = st.radio("Senior citizen", ["No", "Yes"], horizontal=True)
    partner = st.radio("Has a partner", ["No", "Yes"], horizontal=True)
    dependents = st.radio("Has dependents", ["No", "Yes"], horizontal=True)

row = pd.DataFrame([{
    "tenure": tenure, "MonthlyCharges": monthly, "Contract": contract, "InternetService": internet,
    "PaymentMethod": payment, "PaperlessBilling": paperless, "TechSupport": support,
    "OnlineSecurity": security, "SeniorCitizen": senior, "Partner": partner, "Dependents": dependents,
}])
model = load_model()
risk = model.predict_proba(row)[0][1]

st.metric("Chance this customer leaves", f"{risk:.0%}")
st.progress(float(risk))
if risk >= THRESHOLD:
    st.warning("**At risk.** A retention offer may be worth considering.")
else:
    st.success("**Low risk.**")

st.subheader("What drives this prediction")
st.bar_chart(reasons(model, row), horizontal=True)
st.caption("Bars to the right raise the risk of leaving; bars to the left lower it. "
           "About 27% of customers in the data left, so that is the typical starting point.")
st.caption("Trained on 7,043 customers from a sample telecom dataset. A learning project.")
