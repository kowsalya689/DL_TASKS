"""Predict whether a person earns more than $50K, then audit the model for fairness. Saves model.joblib."""
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

URL = "https://raw.githubusercontent.com/amueller/introduction_to_ml_with_python/master/data/adult.data"
COLUMNS = ["age", "workclass", "fnlwgt", "education", "education_num", "marital_status", "occupation",
           "relationship", "race", "sex", "capital_gain", "capital_loss", "hours_per_week",
           "native_country", "income"]
# The model never sees sex, race or relationship (which gives away sex: Husband / Wife), or native country.
NUMBERS = ["age", "education_num", "hours_per_week", "capital_gain", "capital_loss"]
CATEGORIES = ["workclass", "marital_status", "occupation"]
FEATURES = NUMBERS + CATEGORIES
AUDIT_GROUPS = ["sex", "race"]


def load():
    df = pd.read_csv(URL, header=None, names=COLUMNS, skipinitialspace=True, na_values="?")
    df = df.drop_duplicates().reset_index(drop=True)  # 24 exact copies
    df[CATEGORIES] = df[CATEGORIES].fillna("Unknown")
    return df


def build_model(classifier, scale):
    prepare = ColumnTransformer([
        ("num", StandardScaler() if scale else "passthrough", NUMBERS),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORIES),
    ])
    return make_pipeline(prepare, classifier)


def audit(test, pred, group):
    """For each group: how many are in the test data, how often the model says '>50K', how often they
    really earn >50K, and how many of the real high earners the model finds (recall)."""
    rows = {}
    for name, part in test.assign(pred=pred).groupby(group):
        if len(part) < 100:
            continue  # too few people for reliable numbers
        rows[name] = {"people": len(part), "really earn >50K": part.high.mean(), "model says >50K": part.pred.mean(),
                      "high earners found (recall)": recall_score(part.high, part.pred),
                      "precision": precision_score(part.high, part.pred, zero_division=0)}
    return pd.DataFrame(rows).T


def main():
    df = load()
    y = (df.income == ">50K").astype(int)
    train_idx, test_idx = train_test_split(df.index, test_size=0.2, random_state=42, stratify=y)
    X_train, X_test, y_train, y_test = df.loc[train_idx, FEATURES], df.loc[test_idx, FEATURES], y[train_idx], y[test_idx]
    print(f"{len(df)} people, {y.mean():.1%} earn more than $50K\n")

    candidates = {
        "Always predict '<=50K' (baseline)": build_model(DummyClassifier(strategy="most_frequent"), True),
        "Logistic regression": build_model(LogisticRegression(max_iter=2000), True),
        "Gradient boosting": build_model(HistGradientBoostingClassifier(random_state=42), False),
    }
    print(f"{'Model':36s}{'accuracy':>9s}{'ROC AUC':>9s}{'precision':>10s}{'recall':>8s}")
    for name, model in candidates.items():
        model.fit(X_train, y_train)
        p, pred = model.predict_proba(X_test)[:, 1], model.predict(X_test)
        print(f"{name:36s}{accuracy_score(y_test, pred):9.3f}{roc_auc_score(y_test, p):9.3f}"
              f"{precision_score(y_test, pred, zero_division=0):10.2f}{recall_score(y_test, pred):8.2f}")

    model = candidates["Gradient boosting"]
    test = df.loc[test_idx, AUDIT_GROUPS].assign(high=y_test.to_numpy())
    pred = model.predict(X_test)
    audits = {g: audit(test, pred, g) for g in AUDIT_GROUPS}
    for g, table in audits.items():
        print(f"\nFairness audit by {g} (test data):\n{table.round(2).to_string()}")

    final = build_model(HistGradientBoostingClassifier(random_state=42), False).fit(df[FEATURES], y)
    options = {c: sorted(df[c].unique()) for c in CATEGORIES}
    joblib.dump({"model": final, "audits": audits, "options": options,
                 "defaults": df[NUMBERS].median().to_dict(), "ranges": {c: (int(df[c].min()), int(df[c].max())) for c in NUMBERS}},
                "model.joblib")
    print("\nSaved model.joblib")


if __name__ == "__main__":
    main()
