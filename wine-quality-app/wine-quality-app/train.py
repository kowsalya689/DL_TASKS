"""Train a wine quality model and save it to model.joblib."""
import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

URL = "https://raw.githubusercontent.com/dsrscientist/DSData/master/winequality-red.csv"


def load():
    df = pd.read_csv(URL)
    # 240 rows are exact copies of other rows. Keeping them would let the same wine appear in both
    # the training and the test data, which makes the scores look better than they really are.
    return df.drop_duplicates().reset_index(drop=True)


def main():
    df = load()
    X, y = df.drop(columns="quality"), df["quality"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"{len(df)} different wines after removing duplicates; quality ranges {y.min()} to {y.max()}\n")

    candidates = {
        "Always predict the average (baseline)": DummyRegressor(),
        "Linear regression": make_pipeline(StandardScaler(), LinearRegression()),
        "Random forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state=42),
    }
    print(f"{'Model':40s}{'CV error':>9s}{'test error':>11s}{'R2':>7s}{'within 1 point':>16s}")
    for name, model in candidates.items():
        cv = -cross_val_score(model, X_train, y_train, cv=5, scoring="neg_mean_absolute_error").mean()
        pred = model.fit(X_train, y_train).predict(X_test)
        within = np.mean(np.abs(pred - y_test) <= 1)
        print(f"{name:40s}{cv:9.3f}{mean_absolute_error(y_test, pred):11.3f}{r2_score(y_test, pred):7.2f}{within:16.0%}")

    model = candidates["Random forest"].fit(X, y)  # final model uses all the data
    importance = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
    print("\nWhat the random forest relies on most:")
    print(importance.head(5).round(3).to_string())
    joblib.dump({"model": model, "medians": X.median().to_dict(), "ranges": {c: (X[c].min(), X[c].max()) for c in X.columns},
                 "importance": importance.to_dict(), "mean_quality": float(y.mean())}, "model.joblib")
    print("\nSaved model.joblib")


if __name__ == "__main__":
    main()
