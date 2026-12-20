# Titanic Survival Predictor (web app)

A small machine learning web app. Enter a passenger's details (sex, age, ticket class, family aboard, fare, port) and it estimates their chance of surviving the 1912 sinking.

**Model:** random forest (scikit-learn), compared with logistic regression and a "always predict died" baseline
**Data:** 891 Titanic passengers

| Model | Cross-validation accuracy | Test accuracy |
|-------|---------------------------|---------------|
| Always predict "died" (baseline) | 0.617 | 0.615 |
| Logistic regression | 0.798 | 0.804 |
| Random forest (used) | 0.817 | 0.816 |

On the test set the random forest finds 93% of those who died but only 64% of those who survived. Results can differ slightly between library versions.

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
- `train.py` loads the data, compares three models, and saves the random forest to `model.joblib`
- `app.py` is the Streamlit web page
- `requirements.txt` lists the libraries

## What the model learned
Women and first-class passengers had much higher survival rates than men and third-class passengers, matching the historical record ("women and children first").

## Limitations
- Only 891 passengers, so predictions are rough estimates.
- Missing ages are filled with the median age.
- Names, cabins and ticket numbers are not used.
- A learning project, not a historical judgement of any person.

## Ideas to improve
- Create new features, such as family size or the title in the name (Mr, Mrs, Miss)
- Show which features matter most with a chart
- Deploy it free on [Streamlit Community Cloud](https://streamlit.io/cloud)
