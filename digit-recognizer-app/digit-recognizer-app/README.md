# Handwritten Digit Recognizer (draw and predict)

A deep learning web app. **Draw a digit (0-9) with your mouse or finger and a convolutional neural network (CNN) guesses it instantly**, showing its top 3 guesses with confidence.

![Screenshot of the app recognising a hand-drawn 8](screenshot.png)

**Model:** small CNN (Keras / TensorFlow): 2 convolution layers, dropout, 1 hidden layer
**Data:** MNIST, 60,000 training and 10,000 test images of handwritten digits
**Test accuracy:** 99.13% on the 10,000 MNIST test images
**App:** Gradio (a drawing pad plus a prediction panel)

## Run it

```bash
pip install -r requirements.txt
python app.py
```

Open the link it prints (usually http://127.0.0.1:7860). **Click the brush icon (the pencil on the left of the canvas) first, then draw.** The trained model `digit_cnn.keras` is included, so the app starts straight away. To train it again (about 1.5 minutes on a CPU):

```bash
python train.py
```

If the saved model fails to load (for example with a very different TensorFlow version), delete `digit_cnn.keras` and the app will download MNIST and train a new one on startup.

## Files
- `app.py` is the Gradio drawing app
- `train.py` builds, trains and evaluates the CNN and saves it
- `digits.py` loads MNIST and turns a drawing into the 28x28 format the model expects
- `digit_cnn.keras` is the trained model

## What makes drawn digits work
A model that scores 99% on MNIST can still fail on your own drawing, because MNIST digits are prepared in a particular way. Two things help:

1. **Preprocessing (`digits.py`)** copies how MNIST was made: crop to the strokes, scale the digit to fit a 20x20 box, then centre it in a 28x28 image using its centre of mass.
2. **Augmentation (`train.py`)** adds small random shifts and zooms while training, so the model copes with digits that are drawn off-centre or at a different size.

## How I tested the app
- 99.13% accuracy on the 10,000 MNIST test images.
- I also drove the real app in a browser with scripted mouse strokes: 59 drawings of the digits 0, 1, 2, 3, 4, 6, 7, 8 and 9, and all 59 were recognised correctly, each prediction appearing in about 0.3 seconds. The digit 5 was not tested.

These are neat computer-drawn shapes, not real handwriting, so **real handwriting will be less accurate**. Digits drawn with a very thin line, or very differently from US-style digits (for example a 7 with a crossbar, or a 1 with a base), are more likely to be misread. A crossed 7 in my testing came out as a 2 at 63% confidence.

## Limitations
- It only recognises single digits, not several digits or letters.
- Draw with a thick stroke, one digit at a time.
- The Gradio drawing pad starts with no tool selected, so you need to click the brush icon once. (I tried selecting it automatically, but that made the canvas misplace itself in a few percent of page loads in my tests, so I left it manual.)
- MNIST is a clean, solved dataset. It is a good first deep learning project, but it is not hard.

## Ideas to improve
- Collect your own drawn digits and see how accuracy changes
- Add extra drawing styles (crossed 7s, 1s with a base) to the training data
- Compare with the simple dense network from the first project, and with a larger CNN
- Deploy it free on [Hugging Face Spaces](https://huggingface.co/spaces) (Gradio apps are supported there directly)
