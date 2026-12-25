import os

import gradio as gr
import numpy as np

from digits import preprocess
from train import MODEL_FILE, main as train_model

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
from tensorflow import keras  # noqa: E402

if not os.path.exists(MODEL_FILE):
    print("First run: downloading the data and training the model (about a minute)...")
    train_model()
model = keras.models.load_model(MODEL_FILE)


def strokes(sketch):
    """Get the drawn strokes as a 2D array (bright where you drew), from Gradio's sketchpad value."""
    if sketch is None:
        return None
    layers = [np.asarray(layer) for layer in sketch.get("layers", [])]
    layers = [layer[..., 3] for layer in layers if layer.ndim == 3 and layer.shape[-1] == 4]
    if layers:
        return np.max(layers, axis=0)  # the alpha channel is non-zero wherever there is ink
    composite = sketch.get("composite")
    if composite is None:
        return None
    gray = np.asarray(composite)[..., :3].mean(axis=-1)
    return 255 - gray if gray.mean() > 127 else gray  # dark ink on white -> bright ink


def predict(sketch):
    image = preprocess(strokes(sketch)) if strokes(sketch) is not None else None
    if image is None:
        return None
    probs = model.predict(image, verbose=0)[0]
    return {str(digit): float(p) for digit, p in enumerate(probs)}


with gr.Blocks(title="Digit Recognizer") as demo:
    gr.Markdown("# ✍️ Handwritten Digit Recognizer\n"
                "Draw a single digit (0-9) with a thick stroke, and a neural network guesses it. "
                "**First click the brush icon (the pencil on the left of the canvas), then draw.** "
                "Use the bin icon at the top right of the canvas to start again.")
    with gr.Row():
        sketch = gr.Sketchpad(label="Draw here", canvas_size=(300, 300), type="numpy",
                              brush=gr.Brush(default_size=20, colors=["#000000"], color_mode="fixed"))
        label = gr.Label(label="Prediction", num_top_classes=3)
    sketch.change(predict, sketch, label, show_progress="hidden")
    gr.Markdown("A small CNN trained on MNIST (60,000 handwritten digits). A learning project.")

if __name__ == "__main__":
    demo.launch()
