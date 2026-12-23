"""Train a customer churn model on the Telco dataset and save it to model.joblib."""
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
NUMBERS = ["tenure", "MonthlyCharges"]
CATEGORIES = ["Contract", "InternetService", "PaymentMethod", "PaperlessBilling",
              "TechSupport", "OnlineSecurity", "SeniorCitizen", "Partner", "Dependents"]
THRESHOLD = 0.35  # flag a customer as "at risk" at this probability (churners are the minority)


def build_model(classifier, scale=True):
    prepare = ColumnTransformer([
        ("num", StandardScaler() if scale else "passthrough", NUMBERS),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORIES),
    ])
    return make_pipeline(prepare, classifier)


def load():
    df = pd.read_csv(URL)
    df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})
    return df[NUMBERS + CATEGORIES], (df["Churn"] == "Yes").astype(int)


def main():
    X, y = load()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    print(f"{len(X)} customers, {y.mean():.1%} churned\n")

    candidates = {
        "Always predict 'stays' (baseline)": build_model(DummyClassifier(strategy="most_frequent")),
        "Logistic regression": build_model(LogisticRegression(max_iter=1000)),
        "Gradient boosting": build_model(HistGradientBoostingClassifier(random_state=42), scale=False),
    }
    print(f"{'Model':36s}{'accuracy':>9s}{'ROC AUC':>9s}   at threshold {THRESHOLD}: precision  recall")
    for name, model in candidates.items():
        model.fit(X_train, y_train)
        p = model.predict_proba(X_test)[:, 1]
        flag = (p >= THRESHOLD).astype(int)
        print(f"{name:36s}{accuracy_score(y_test, model.predict(X_test)):9.3f}{roc_auc_score(y_test, p):9.3f}"
              f"{precision_score(y_test, flag, zero_division=0):26.2f}{recall_score(y_test, flag):9.2f}")

    model = candidates["Logistic regression"].fit(X, y)  # final model uses all the data
    joblib.dump(model, "model.joblib")
    print("\nSaved model.joblib")


if __name__ == "__main__":
    main()
