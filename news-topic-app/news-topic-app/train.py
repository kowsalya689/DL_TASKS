"""Train a news topic classifier on AG News and save it to model.joblib."""
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.pipeline import make_pipeline

BASE = "https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv/"
TOPICS = ["World", "Sports", "Business", "Sci/Tech"]


def load(filename):
    df = pd.read_csv(BASE + filename, header=None, names=["label", "title", "body"])
    text = (df.title + " " + df.body).str.replace("\\", " ", regex=False)
    return text, df.label - 1


def build_model():
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=100_000, sublinear_tf=True),
        LogisticRegression(max_iter=300, C=10),
    )


def main():
    X_train, y_train = load("train.csv")
    X_test, y_test = load("test.csv")
    model = build_model().fit(X_train, y_train)
    print(classification_report(y_test, model.predict(X_test), target_names=TOPICS))
    joblib.dump(model, "model.joblib")
    print("Saved model.joblib")


if __name__ == "__main__":
    main()
