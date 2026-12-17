# California House Price Predictor (web app)

A small machine learning web app. Move the sliders to describe a neighbourhood and it estimates the median house value.

**Model:** Gradient boosting regression (scikit-learn)
**Data:** California housing census data from 1990 (about 20,600 districts)

| Model | Average error | R2 |
|-------|---------------|----|
| Linear regression (baseline) | $50,670 | 0.625 |
| Gradient boosting (used) | $32,363 | 0.824 |

Results are on held-out test data and can differ slightly between library versions.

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
- `train.py` loads the data, compares two models, and saves the better one to `model.joblib`
- `app.py` is the Streamlit web page
- `requirements.txt` lists the libraries

## Limitations
- The data is from 1990, so prices are far below today's market.
- Values are capped at about $500,000.
- The app uses four example regions and fills in the number of bedrooms as an estimate.

## Ideas to improve
- Let the user pick a point on a map
- Show which inputs matter most for the price
- Deploy it free on [Streamlit Community Cloud](https://streamlit.io/cloud)
