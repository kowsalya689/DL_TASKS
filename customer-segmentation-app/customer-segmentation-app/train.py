"""Group mall customers into segments with K-means and save the model to model.joblib."""
import joblib
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

URL = "https://raw.githubusercontent.com/tirthajyoti/Machine-Learning-with-Python/master/Datasets/Mall_Customers.csv"
FEATURES = ["income", "spending"]
K = 5

# friendly names, chosen from the income and spending level of each group's centre
NAMES = {
    ("Low", "Low"): "Budget savers",
    ("Low", "High"): "Spenders on a budget",
    ("Mid", "Mid"): "Average customers",
    ("High", "Low"): "Careful high earners",
    ("High", "High"): "Big spenders",
}


def level(value, low=40, high=70):
    return "Low" if value < low else "High" if value > high else "Mid"


def load():
    df = pd.read_csv(URL).rename(columns={"Annual Income (k$)": "income", "Spending Score (1-100)": "spending"})
    return df[["Age", "Gender", *FEATURES]]


def main():
    df = load()
    X = df[FEATURES]

    print("Choosing the number of groups (higher silhouette = better separated):")
    for k in range(2, 9):
        labels = KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(X)
        print(f"  k={k}  silhouette {silhouette_score(X, labels):.3f}")

    km = KMeans(n_clusters=K, n_init=10, random_state=42).fit(X)
    segment_names = {}
    for i, (income, spending) in enumerate(km.cluster_centers_):
        segment_names[i] = NAMES.get((level(income), level(spending)), f"Group {i + 1}")
    summary = df.assign(segment=[segment_names[c] for c in km.labels_]).groupby("segment").agg(
        customers=("income", "size"), avg_income=("income", "mean"),
        avg_spending=("spending", "mean"), avg_age=("Age", "mean")).round(1)
    print(summary)
    joblib.dump({"model": km, "names": segment_names}, "model.joblib")
    print("Saved model.joblib")


if __name__ == "__main__":
    main()
