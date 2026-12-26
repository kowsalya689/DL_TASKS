# Red Wine Quality Predictor (web app)

A small machine learning web app. Set the chemical measurements of a red wine (alcohol, acidity, sulphates and so on) with sliders and it predicts the quality score, from 0 to 10, that wine tasters would give it.

**Model:** random forest regression (scikit-learn), compared with linear regression and a "predict the average" baseline
**Data:** red "Vinho Verde" wines from Portugal, 1,359 different wines after removing duplicates (11 chemical measurements, quality scores from 3 to 8)

## Results on test data (20% of wines held back)

| Model | Average error (points) | R2 |
|-------|------------------------|-----|
| Always predict the average (baseline) | 0.705 | -0.01 |
| Linear regression | 0.504 | 0.39 |
| **Random forest (used)** | **0.465** | **0.46** |

The average error is how far the prediction is from the real score, in quality points. 5-fold cross-validation on the training data gave similar errors (0.504 for the random forest), so the test result is not a lucky split. R2 says what share of the differences between wines the model explains: 0.46 means **a bit under half**.

**A warning about "within 1 point" scores:** about 90% of the random forest's predictions are within 1 point of the real score. That sounds good, but the "always predict the average" baseline gets 82%, because nearly all wines score 5 or 6. That is why this README uses average error and R2 instead.

Results can differ slightly between library versions. Run `python train.py` to print the full table.

## What the model relies on
Alcohol is the strongest signal (29% of the model's importance), followed by sulphates, volatile acidity (a vinegar-like flaw), total sulfur dioxide and chlorides. The app shows this as a chart.

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

The first run downloads the data and trains the model (a few seconds).

## Files
- `train.py` loads the data, removes duplicates, compares three models, and saves the random forest to `model.joblib`
- `app.py` is the Streamlit web page
- `requirements.txt` lists the libraries

## A data-cleaning lesson
240 of the 1,599 rows in the original file are exact copies of other rows. If they are kept, the same wine can end up in both the training and the test data, and the model is then partly tested on wines it has already seen, which inflates the score. `train.py` removes them before splitting.

## Limitations
- Quality scores are tasters' opinions, which vary. Chemistry explains less than half of the differences.
- Only red Vinho Verde wine, so it says nothing about other wines.
- Few wines at the extremes (only 10 scored 3 and 18 scored 8), so scores near 3 and 8 are poorly predicted. The model leans towards the middle.
- A learning project, not a wine critic.

## Ideas to improve
- Try white wine as well (the same dataset exists for white wine) and compare
- Treat it as classification (good wine = score 7 or more) and look at precision and recall
- Try gradient boosting and tune the settings
- Deploy it free on [Streamlit Community Cloud](https://streamlit.io/cloud)
