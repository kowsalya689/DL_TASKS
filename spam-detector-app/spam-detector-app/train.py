"""Train a spam detector on the SMS Spam Collection and save it to model.joblib."""
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

URL = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"


def build_model():
    return make_pipeline(
        TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2),
        LogisticRegression(max_iter=1000, class_weight="balanced"),
    )


def main():
    df = pd.read_csv(URL, sep="\t", header=None, names=["label", "text"], quoting=3)
    df = df.drop_duplicates("text")
    y = (df.label == "spam").astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        df.text, y, test_size=0.2, random_state=42, stratify=y)

    model = build_model().fit(X_train, y_train)
    print(classification_report(y_test, model.predict(X_test), target_names=["ham", "spam"]))

    model.fit(df.text, y)  # final model uses all the data
    joblib.dump(model, "model.joblib")
    print("Saved model.joblib")


if __name__ == "__main__":
    main()
