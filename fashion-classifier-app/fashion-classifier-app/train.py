"""Train an image classifier on Fashion-MNIST and save it to model.joblib."""
import gzip
import os
import urllib.request

import joblib
import numpy as np
from sklearn.metrics import classification_report
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASE = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"
CLASSES = ["T-shirt", "Trouser", "Pullover", "Dress", "Coat",
           "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]


def _read(filename, offset):
    os.makedirs("data", exist_ok=True)
    path = os.path.join("data", filename)
    if not os.path.exists(path):
        urllib.request.urlretrieve(BASE + filename, path)
    with gzip.open(path) as f:
        return np.frombuffer(f.read(), np.uint8, offset=offset)


def load(split):
    """split is 'train' or 't10k'. Returns images (N, 784) scaled 0-1 and labels."""
    images = _read(f"{split}-images-idx3-ubyte.gz", 16).reshape(-1, 784) / 255.0
    labels = _read(f"{split}-labels-idx1-ubyte.gz", 8)
    return images, labels


def main():
    X_train, y_train = load("train")
    X_test, y_test = load("t10k")
    model = make_pipeline(
        StandardScaler(),
        MLPClassifier(hidden_layer_sizes=(256, 128), early_stopping=True,
                      n_iter_no_change=3, random_state=42),
    ).fit(X_train, y_train)
    print(classification_report(y_test, model.predict(X_test), target_names=CLASSES))
    joblib.dump(model, "model.joblib")
    print("Saved model.joblib")


if __name__ == "__main__":
    main()
