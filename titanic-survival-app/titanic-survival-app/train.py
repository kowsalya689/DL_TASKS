"""Train a Titanic survival model and save it to model.joblib."""
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

URL = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv"
NUMBERS = ["age", "sibsp", "parch", "fare"]
CATEGORIES = ["pclass", "sex", "embarked"]


def build_model(classifier):
    prepare = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMBERS),
        ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                              OneHotEncoder(handle_unknown="ignore")), CATEGORIES),
    ])
    return make_pipeline(prepare, classifier)


def main():
    df = pd.read_csv(URL)
    X, y = df[NUMBERS + CATEGORIES], df["survived"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    candidates = {
        "Always predict 'died' (baseline)": DummyClassifier(strategy="most_frequent"),
        "Logistic regression": LogisticRegression(max_iter=1000),
        "Random forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=3, random_state=42),
    }
    for name, clf in candidates.items():
        cv = cross_val_score(build_model(clf), X_train, y_train, cv=5).mean()
        test = accuracy_score(y_test, build_model(clf).fit(X_train, y_train).predict(X_test))
        print(f"{name:34s} cross-validation {cv:.3f}   test {test:.3f}")

    model = build_model(candidates["Random forest"]).fit(X_train, y_train)
    print(classification_report(y_test, model.predict(X_test), target_names=["died", "survived"]))
    model.fit(X, y)  # final model uses all the data
    joblib.dump(model, "model.joblib")
    print("Saved model.joblib")


if __name__ == "__main__":
    main()
