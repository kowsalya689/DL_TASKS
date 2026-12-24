"""Forecast monthly airline passengers: compare simple and statistical models."""
import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

URL = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/airline-passengers.csv"
TEST_MONTHS = 24
warnings.filterwarnings("ignore")


def load():
    df = pd.read_csv(URL)
    series = pd.Series(df["Passengers"].to_numpy(float), index=pd.PeriodIndex(df["Month"], freq="M"))
    return series


def seasonal_naive(train, steps):
    """Baseline: predict the same month of last year."""
    last_year = train.iloc[-12:].to_numpy()
    return np.array([last_year[i % 12] for i in range(steps)])


def holt_winters(train, steps, with_interval=False):
    fit = ExponentialSmoothing(train.to_numpy(), trend="add", seasonal="mul",
                               seasonal_periods=12).fit()
    mean = fit.forecast(steps)
    if not with_interval:
        return mean
    # wide range: simulate 1,000 possible futures from the fitted model and take the 5th and 95th percentile
    futures = fit.simulate(steps, repetitions=1000, anchor="end", random_state=42)
    low, high = np.percentile(futures, [5, 95], axis=1)
    return mean, low, high


def sarima(train, steps, with_interval=False):
    """Seasonal ARIMA on the log of the data (so the growing seasonal swings are stable)."""
    fit = SARIMAX(np.log(train.to_numpy()), order=(0, 1, 1), seasonal_order=(0, 1, 1, 12)).fit(disp=False)
    result = fit.get_forecast(steps)
    mean = np.exp(result.predicted_mean)
    if not with_interval:
        return mean
    low, high = np.exp(result.conf_int(alpha=0.1)).T  # 90% range
    return mean, low, high


MODELS = {"Seasonal naive (baseline)": seasonal_naive, "Holt-Winters": holt_winters, "SARIMA": sarima}


def backtest(series, model, origins, horizon=12):
    """Pretend to forecast from several past dates and average the errors."""
    errors = []
    for end in origins:
        train, actual = series.iloc[:end], series.iloc[end:end + horizon].to_numpy()
        pred = np.asarray(model(train, horizon))
        errors.append((np.mean(np.abs(pred - actual)), np.mean(np.abs(pred - actual) / actual) * 100))
    return np.mean(errors, axis=0)


def interval_coverage(series, origins, horizon=12):
    """How often did the actual value land inside the forecast range?"""
    hits = []
    for end in origins:
        _, low, high = holt_winters(series.iloc[:end], horizon, with_interval=True)
        actual = series.iloc[end:end + horizon].to_numpy()
        hits += list((actual >= low) & (actual <= high))
    return np.mean(hits)


def main():
    series = load()
    print(f"{len(series)} months ({series.index[0]} to {series.index[-1]})\n")

    train, test = series.iloc[:-TEST_MONTHS], series.iloc[-TEST_MONTHS:]
    print(f"Test 1: train on everything before the last {TEST_MONTHS} months, forecast those {TEST_MONTHS}")
    print(f"{'Model':28s}{'avg error (passengers)':>24s}{'avg error (%)':>15s}")
    for name, model in MODELS.items():
        pred = np.asarray(model(train, TEST_MONTHS))
        mae = np.mean(np.abs(pred - test.to_numpy()))
        mape = np.mean(np.abs(pred - test.to_numpy()) / test.to_numpy()) * 100
        print(f"{name:28s}{mae:24.1f}{mape:14.1f}%")

    origins = [len(series) - 12 * k for k in range(5, 0, -1)]  # 5 different forecast dates
    print("\nTest 2: five separate 12-month forecasts from different dates, averaged")
    print(f"{'Model':28s}{'avg error (passengers)':>24s}{'avg error (%)':>15s}")
    for name, model in MODELS.items():
        mae, mape = backtest(series, model, origins)
        print(f"{name:28s}{mae:24.1f}{mape:14.1f}%")
    print(f"\nThe Holt-Winters forecast range (5th to 95th percentile) contained "
          f"{interval_coverage(series, origins):.0%} of the actual values in Test 2")


if __name__ == "__main__":
    main()
