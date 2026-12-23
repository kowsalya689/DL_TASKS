# Customer Churn Predictor (web app)

A small machine learning web app for a business problem: **which customers are about to leave?** Describe a telecom customer (contract, months with the company, monthly bill, services and so on) and it shows their chance of churning, plus a chart of what pushed that risk up or down.

**Model:** logistic regression (scikit-learn), chosen because it can explain its predictions
**Data:** Telco Customer Churn, 7,043 customers, 26.5% of whom left

## Results on test data (20% of customers held back)

| Model | Accuracy | ROC AUC | Precision* | Recall* |
|-------|----------|---------|-----------|---------|
| Always predict "stays" (baseline) | 0.735 | 0.500 | 0.00 | 0.00 |
| Logistic regression (used) | 0.798 | 0.836 | 0.54 | 0.71 |
| Gradient boosting | 0.794 | 0.836 | 0.56 | 0.69 |

\*For flagging customers whose predicted chance of leaving is 35% or more.

**Why accuracy is not enough:** a model that says "everyone stays" is already 73.5% accurate, but it finds no one who will leave. So the table also shows ROC AUC (0.5 is guessing, 1.0 is perfect) and recall: at the 35% threshold the model catches 71% of the customers who actually left, and 54% of the customers it flags really do leave.

The more complex model was no better than the simpler one, so the simpler, explainable model is used. Results can differ slightly between library versions.

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

The first run downloads the data and trains the model (a few seconds). You can also run `python train.py`, which prints the table above.

## Files
- `train.py` loads the data, compares three models, and saves the logistic regression to `model.joblib`
- `app.py` is the Streamlit web page
- `requirements.txt` lists the libraries

## What the model learned
Customers on month-to-month contracts, with few months of tenure, paying by electronic check or using fiber internet without tech support, are the most likely to leave. Customers on two-year contracts with a long history are the least likely.

## Limitations
- The explanation chart shows what the model learned, which is **not the same as the cause**. Offering a discount may not stop someone leaving.
- A customer can look low-risk and still leave, and the other way round. About 1 in 2 flagged customers will stay.
- The 35% threshold is a choice. A lower one catches more leavers but flags more customers who would have stayed.
- One sample dataset, and only 11 of its 19 customer fields are used.

## Ideas to improve
- Choose the threshold from the cost of a retention offer compared with the value of a customer
- Add the remaining fields and compare
- Show a chart of the ROC curve
- Deploy it free on [Streamlit Community Cloud](https://streamlit.io/cloud)
