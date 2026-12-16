# Spam Message Detector (web app)

A small machine learning web app. Paste an SMS message and it tells you if it looks like spam.

**Model:** TF-IDF word features + logistic regression (scikit-learn)
**Data:** SMS Spam Collection (about 5,100 unique messages)
**Test results:** 98% accuracy, spam precision 0.92, spam recall 0.92

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

The first run downloads the data and trains the model (a few seconds). You can also train it yourself:

```bash
python train.py
```

## Files
- `train.py` loads the data, trains and evaluates the model, and saves `model.joblib`
- `app.py` is the Streamlit web page
- `requirements.txt` lists the libraries

## Limitations
- Trained on English SMS text from one dataset, so newer kinds of spam may be missed.
- It is a learning project, not a production spam filter.

## Ideas to improve
- Try a neural network or a transformer and compare the results
- Add a chart showing which words push a message towards spam
- Deploy it free on [Streamlit Community Cloud](https://streamlit.io/cloud)
