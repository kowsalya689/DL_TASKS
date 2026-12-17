"""Train a house price model on the California housing data and save it to model.joblib."""
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

URL = "https://raw.githubusercontent.com/ageron/handson-ml2/master/datasets/housing/housing.csv"
TARGET = "median_house_value"
CATEGORY = "ocean_proximity"


def build_model(regressor):
    prepare = ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), [CATEGORY])],
        remainder="passthrough",
    )
    return make_pipeline(prepare, regressor)


def main():
    df = pd.read_csv(URL)
    X, y = df.drop(columns=TARGET), df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # a simple baseline to compare against (it cannot handle missing values, so fill them)
    base = build_model(LinearRegression()).fit(X_train.fillna(X_train.median(numeric_only=True)), y_train)
    pred = base.predict(X_test.fillna(X_train.median(numeric_only=True)))
    print(f"Linear regression    average error ${mean_absolute_error(y_test, pred):,.0f}  R2 {r2_score(y_test, pred):.3f}")

    model = build_model(HistGradientBoostingRegressor(random_state=42)).fit(X_train, y_train)
    pred = model.predict(X_test)
    print(f"Gradient boosting    average error ${mean_absolute_error(y_test, pred):,.0f}  R2 {r2_score(y_test, pred):.3f}")

    model.fit(X, y)  # final model uses all the data
    joblib.dump({"model": model, "medians": X.median(numeric_only=True).to_dict()}, "model.joblib")
    print("Saved model.joblib")


if __name__ == "__main__":
    main()
