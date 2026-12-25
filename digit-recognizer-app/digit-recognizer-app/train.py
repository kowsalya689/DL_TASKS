"""Train a small CNN on MNIST and save it to digit_cnn.keras."""
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from tensorflow import keras
from tensorflow.keras import layers

from digits import load

MODEL_FILE = "digit_cnn.keras"


def build_model():
    return keras.Sequential([
        layers.Input(shape=(28, 28, 1)),
        # small random shifts and zooms during training make the model cope with hand-drawn digits
        layers.RandomTranslation(0.1, 0.1),
        layers.RandomZoom(0.1),
        layers.Conv2D(32, 3, activation="relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(64, 3, activation="relu"),
        layers.MaxPooling2D(),
        layers.Flatten(),
        layers.Dropout(0.3),
        layers.Dense(128, activation="relu"),
        layers.Dense(10, activation="softmax"),
    ])


def main(epochs=8):
    keras.utils.set_random_seed(42)
    X_train, y_train = load("train")
    X_test, y_test = load("t10k")
    model = build_model()
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model.fit(X_train, y_train, validation_split=0.1, epochs=epochs, batch_size=128, verbose=2)
    loss, acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"Test accuracy: {acc:.2%}")
    model.save(MODEL_FILE)
    print(f"Saved {MODEL_FILE}")


if __name__ == "__main__":
    main()
