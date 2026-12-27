# Income Predictor and Fairness Audit (web app)

A machine learning web app with a twist. It predicts whether a person earned **more than $50,000 a year**, and then **audits the model for fairness** to see how it treats different groups. The model is never given a person's sex or race, so you might expect it to be neutral. It is not.

**Model:** gradient boosting classifier (scikit-learn), compared with logistic regression and a baseline
**Data:** US Census "Adult" data from 1994, 32,537 people (24.1% earned over $50K)
**Features used:** age, years of education, hours per week, capital gains and losses, employment type, marital status, occupation
**Left out on purpose:** sex, race, relationship (it gives away sex: Husband / Wife), native country, and census weight

## Results on test data (20% of people held back)

| Model | Accuracy | ROC AUC | Precision | Recall |
|-------|----------|---------|-----------|--------|
| Always predict "<=50K" (baseline) | 0.759 | 0.500 | 0.00 | 0.00 |
| Logistic regression | 0.854 | 0.909 | 0.74 | 0.61 |
| **Gradient boosting (used)** | **0.876** | **0.931** | 0.79 | 0.66 |

Precision is how often a ">50K" prediction is right. Recall is the share of real high earners that the model finds. Accuracy alone is misleading here, as the baseline is already 76% accurate.

## The fairness audit

All numbers are for people in the held-back test set.

**By sex**

| | People | Really earn >50K | Model says >50K | Recall | Precision |
|---|---|---|---|---|---|
| Female | 2,130 | 12% | 8% | 57% | 88% |
| Male | 4,378 | 30% | 26% | 68% | 78% |

**By race** (groups with fewer than 100 test people are not shown)

| | People | Really earn >50K | Model says >50K | Recall | Precision |
|---|---|---|---|---|---|
| Asian-Pac-Islander | 208 | 26% | 26% | 65% | 65% |
| Black | 644 | 14% | 10% | 64% | 88% |
| White | 5,525 | 26% | 21% | 66% | 79% |

**What this shows**
1. **Leaving out sex does not make a model blind to it.** The model says ">50K" for 26% of men but 8% of women, a gap of more than three times, although it never sees sex. It picks the pattern up from **proxies**: marital status, occupation and hours worked all differ between men and women in this data.
2. **The gap in predictions mostly follows a real gap in the data** (30% of men against 12% of women earned over $50K in 1994). So the model is, in large part, repeating a pattern it was shown.
3. **But the errors are not equal.** The model finds 68% of high-earning men and only 57% of high-earning women, so real high earners who are women are missed more often. For race, the Black group is predicted ">50K" less often (10%) than it really occurs (14%).

These numbers come from one test split, so they would move a little with a different split. The audit looks only at sex and race, and not at other groups or at combinations of them. It describes the model, and it does not explain why the data looks this way.

Results can differ slightly between library versions. Run `python train.py` to print everything.

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

The first run downloads the data and trains the model (under a minute). The app has two tabs: **Predict** and **Fairness audit**.

## Files
- `train.py` loads the data, compares three models, runs the fairness audit, and saves `model.joblib`
- `app.py` is the Streamlit web page
- `requirements.txt` lists the libraries

## Limitations
- The data is from 1994 and US-only, so it says nothing about incomes today.
- Income is only recorded as above or below $50K, not as an amount.
- **A model like this must not be used to make real decisions about people** (hiring, lending, insurance). The audit shows why.

## Ideas to improve
- Try a different decision threshold for each group and see how recall and precision change (this is a classic fairness trade-off)
- Add the other fairness measures (for example equalised odds) and compare
- Look at combinations, such as women of each race
- Deploy it free on [Streamlit Community Cloud](https://streamlit.io/cloud)
