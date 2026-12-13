# Deep Learning Classification Mini Projects

Three beginner-friendly classification projects built with TensorFlow / Keras.

| # | Project | Model | Data | Test accuracy |
|---|---------|-------|------|---------------|
| 1 | [Iris flower classification](01_iris_flower_classification.ipynb) | Dense neural network | Iris, 150 samples, 3 classes | 90.0% |
| 2 | [Handwritten digit classification](02_handwritten_digit_classification.ipynb) | CNN | scikit-learn digits, 8x8, 10 classes | 98.3% |
| 3 | [Fashion image classification](03_fashion_image_classification.ipynb) | CNN | Fashion-MNIST, 28x28, 10 classes | 90.5% |

Accuracy can differ slightly between machines and library versions.

## How to run

```bash
pip install -r requirements.txt
jupyter notebook
```

Or upload a notebook to [Google Colab](https://colab.research.google.com) and choose **Runtime > Run all**.
Project 3 needs an internet connection the first time, to download the data.

## Workflow in each notebook
Load data -> preprocess -> build model -> train -> evaluate -> predict
