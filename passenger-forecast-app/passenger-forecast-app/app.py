import numpy as np
import pandas as pd
import streamlit as st

from forecast import MODELS, TEST_MONTHS, holt_winters, load

st.set_page_config(page_title="Passenger Forecast", page_icon="✈️")


@st.cache_data
def history():
    series = load()
    series.index = series.index.to_timestamp()
    return series


@st.cache_data
def forecast(steps):
    series = load()
    mean, low, high = holt_winters(series, steps, with_interval=True)
    index = pd.period_range(series.index[-1] + 1, periods=steps, freq="M").to_timestamp()
    return pd.DataFrame({"Forecast": mean, "Low": low, "High": high}, index=index)


st.title("✈️ Airline Passenger Forecast")
st.write("Forecast monthly airline passengers with time series models, using the classic "
         "1949-1960 dataset.")

tab1, tab2 = st.tabs(["Forecast the future", "Check against the past"])

with tab1:
    steps = st.slider("Months to forecast", 3, 36, 12)
    future = forecast(steps)
    chart = pd.concat([history().rename("History"), future], axis=1)
    st.line_chart(chart, color=["#888888", "#1f77b4", "#aec7e8", "#aec7e8"])
    st.caption("Blue is the forecast; the light lines show a wide range (about 8 in 10 actual values "
               "fell inside it in tests). Holt-Winters model.")
    st.dataframe(future.round(0).astype(int).rename(columns={"Low": "Low end", "High": "High end"})
                 .rename_axis("Month").set_index(future.index.strftime("%Y-%m")))

with tab2:
    st.write(f"Each model sees the data except the last {TEST_MONTHS} months, forecasts those months, "
             "and is then compared with what really happened.")
    name = st.selectbox("Model", list(MODELS))
    series = history()
    train, test = series.iloc[:-TEST_MONTHS], series.iloc[-TEST_MONTHS:]
    series_p = load()
    pred = np.asarray(MODELS[name](series_p.iloc[:-TEST_MONTHS], TEST_MONTHS))
    compare = pd.DataFrame({"Actual": test.to_numpy(), f"{name} forecast": pred}, index=test.index)
    st.line_chart(compare)
    mape = np.mean(np.abs(pred - test.to_numpy()) / test.to_numpy()) * 100
    st.metric("Average error", f"{mape:.1f}%")

st.caption("A learning project. The data is old and very regular, so real-world forecasts are harder.")
