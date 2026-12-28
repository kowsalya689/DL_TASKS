"""Train a movie review sentiment model (positive / negative) and save it to model.joblib."""
import os
import urllib.request
import zipfile

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

URL = "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/movie_reviews.zip"


def load():
    """Returns a DataFrame with the review text and a label (1 = positive, 0 = negative)."""
    os.makedirs("data", exist_ok=True)
    path = os.path.join("data", "movie_reviews.zip")
    if not os.path.exists(path):
        urllib.request.urlretrieve(URL, path)
    rows = []
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            if name.endswith(".txt"):
                rows.append((z.read(name).decode("latin-1"), int(name.split("/")[1] == "pos")))
    return pd.DataFrame(rows, columns=["text", "positive"])


def build_model():
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True, stop_words=None),
        LogisticRegression(C=10, max_iter=2000),
    )


def main():
    df = load()
    X_train, X_test, y_train, y_test = train_test_split(
        df.text, df.positive, test_size=0.2, random_state=42, stratify=df.positive)
    print(f"{len(df)} reviews, {df.positive.mean():.0%} positive\n")

    candidates = {
        "Always predict one class (baseline)": DummyClassifier(strategy="most_frequent"),
        "Naive Bayes (word counts)": make_pipeline(CountVectorizer(min_df=3), MultinomialNB()),
        "Logistic regression (TF-IDF)": build_model(),
    }
    print(f"{'Model':38s}{'CV accuracy':>12s}{'test accuracy':>15s}")
    for name, model in candidates.items():
        cv = cross_val_score(model, X_train, y_train, cv=5).mean()
        test = accuracy_score(y_test, model.fit(X_train, y_train).predict(X_test))
        print(f"{name:38s}{cv:12.3f}{test:15.3f}")

    model = candidates["Logistic regression (TF-IDF)"]
    print("\n" + classification_report(y_test, model.predict(X_test), target_names=["negative", "positive"]))

    words = np.array(model[0].get_feature_names_out())
    order = np.argsort(model[-1].coef_[0])
    print("Words that most point to negative:", ", ".join(words[order[:8]]))
    print("Words that most point to positive:", ", ".join(words[order[::-1][:8]]))

    model.fit(df.text, df.positive)  # final model uses all the data
    joblib.dump(model, "model.joblib")
    print("\nSaved model.joblib")


if __name__ == "__main__":
    main()
