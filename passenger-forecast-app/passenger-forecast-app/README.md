# Airline Passenger Forecast (web app)

A small **time series forecasting** web app. It forecasts monthly airline passengers up to 3 years ahead and lets you check how each model would have done on past data.

**Models compared:** a seasonal naive baseline (repeat last year), Holt-Winters exponential smoothing, and SARIMA (all from `statsmodels`)
**Data:** monthly international airline passengers, 1949 to 1960 (144 months), a classic forecasting dataset

## Results

Errors are the average difference between the forecast and what really happened. Lower is better.

**Test 1:** train on everything before the last 24 months, then forecast those 24 months.

| Model | Average error (passengers) | Average error (%) |
|-------|---------------------------|-------------------|
| Seasonal naive (baseline) | 71.2 | 15.5% |
| **Holt-Winters** | **29.0** | **6.4%** |
| SARIMA | 39.4 | 8.5% |

**Test 2:** five separate 12-month forecasts from different past dates, averaged. One test can be lucky, so this checks that the ranking holds.

| Model | Average error (passengers) | Average error (%) |
|-------|---------------------------|-------------------|
| Seasonal naive (baseline) | 38.4 | 9.7% |
| **Holt-Winters** | **14.1** | **3.5%** |
| SARIMA | 16.4 | 4.1% |

Holt-Winters is the best in both tests, so the app uses it. The forecast range in the app (5th to 95th percentile of 1,000 simulated futures) contained **82%** of the actual values in Test 2. That is a little below the 90% it aims for, so treat it as a rough guide.

Results can differ slightly between library versions.

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

The first run downloads the small data file. To print the results tables above, run `python forecast.py`.

## Files
- `forecast.py` loads the data, defines the three models, and prints the tests above
- `app.py` is the Streamlit web page (a forecast tab and a "check against the past" tab)
- `requirements.txt` lists the libraries

## Why random train/test splits do not work here
For time series, the test data must come *after* the training data. Mixing them would let the model see the future. That is why the tests above always forecast forward from a date.

## Limitations
- Only 144 months of very regular, growing data. Real data is usually noisier.
- Forecasts get less reliable the further ahead you go (the range gets wider).
- It uses only the past values of the series, not outside facts such as fuel prices or events.
- The data ends in 1960, so this is a demonstration, not a current airline forecast.

## Ideas to improve
- Try your own monthly data, such as sales or website visits
- Add a machine learning model (for example a gradient boosting model on lagged values) and compare
- Add a test with an LSTM neural network
- Deploy it free on [Streamlit Community Cloud](https://streamlit.io/cloud)
