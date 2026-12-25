"""Shared helpers: load MNIST, and turn a drawing into the 28x28 format the model expects."""
import gzip
import os
import urllib.request

import numpy as np
from scipy import ndimage

BASE = "https://raw.githubusercontent.com/golbin/TensorFlow-MNIST/master/mnist/data/"


def _read(filename, offset):
    os.makedirs("data", exist_ok=True)
    path = os.path.join("data", filename)
    if not os.path.exists(path):
        urllib.request.urlretrieve(BASE + filename, path)
    with gzip.open(path) as f:
        return np.frombuffer(f.read(), np.uint8, offset=offset)


def load(split):
    """split is 'train' or 't10k'. Returns images (N, 28, 28, 1) scaled 0-1, and labels."""
    images = _read(f"{split}-images-idx3-ubyte.gz", 16).reshape(-1, 28, 28, 1) / 255.0
    return images.astype("float32"), _read(f"{split}-labels-idx1-ubyte.gz", 8)


def preprocess(drawing):
    """Turn a drawing (2D array, bright strokes on a dark background, 0-255) into a 28x28 MNIST-style image.

    MNIST digits are scaled to fit a 20x20 box and then centred by their centre of mass in a 28x28 frame.
    Doing the same here matters a lot for hand-drawn digits."""
    img = np.asarray(drawing, dtype="float32")
    if img.max() <= 0:
        return None  # nothing drawn
    img = img / img.max()
    rows, cols = np.where(img > 0.1)
    img = img[rows.min():rows.max() + 1, cols.min():cols.max() + 1]  # crop to the strokes
    scale = 20.0 / max(img.shape)
    img = ndimage.zoom(img, scale, order=1)
    canvas = np.zeros((28, 28), dtype="float32")
    top, left = (28 - img.shape[0]) // 2, (28 - img.shape[1]) // 2
    canvas[top:top + img.shape[0], left:left + img.shape[1]] = img
    cy, cx = ndimage.center_of_mass(canvas)
    canvas = ndimage.shift(canvas, (14 - cy, 14 - cx), order=1)  # centre by centre of mass
    return np.clip(canvas, 0, 1).reshape(1, 28, 28, 1)
