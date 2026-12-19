# Fashion Image Classifier (web app)

A small deep learning style web app. It recognises 10 kinds of clothing, shoes and bags in 28x28 grayscale pictures. You can check random test images against their true labels, or upload your own picture.

**Model:** neural network with two hidden layers (256 and 128 units), scikit-learn `MLPClassifier`
**Data:** Fashion-MNIST (60,000 training and 10,000 test images)
**Test result:** 88% accuracy

| Easiest classes | F1 score | Hardest classes | F1 score |
|-----------------|----------|-----------------|----------|
| Trouser | 0.98 | Shirt | 0.69 |
| Bag | 0.97 | Pullover | 0.80 |
| Sandal | 0.96 | Coat | 0.82 |

Results can differ slightly between library versions.

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

The first run downloads the data (about 30 MB) and trains the model, which takes about a minute. You can also train it yourself:

```bash
python train.py
```

## Files
- `train.py` downloads the data, trains and evaluates the model, and saves `model.joblib`
- `app.py` is the Streamlit web page
- `requirements.txt` lists the libraries

## Limitations
- Real photos look very different from the training images (plain, centred, small). Uploaded pictures work best with one item on a plain background, and may still be wrong.
- Shirts are often confused with T-shirts, pullovers and coats.
- A convolutional neural network (CNN) would score higher, about 90-92%.

## Ideas to improve
- Replace the model with a CNN in Keras or PyTorch and compare
- Add data augmentation (flips, shifts) to handle real photos better
- Deploy it free on [Streamlit Community Cloud](https://streamlit.io/cloud)
