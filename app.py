"""
Pneumonia Classification Using a Customized CNN — Gradio web application.

Loads a trained Keras CNN (see Human_Disease_Classification_CNN.ipynb for how
it was built and trained) and serves it through a simple upload-and-classify
interface, per the assignment's functional requirements: image upload,
preview, a Classify button, predicted class + per-class probabilities, a
Clear/Reset button, and an academic-use disclaimer.

Academic demonstration only — NOT a medical diagnostic tool.
"""

import time

import gradio as gr
import numpy as np
import tensorflow as tf
from PIL import Image

MODEL_PATH = "pneumonia_cnn_augmented.keras"
IMG_SIZE = 128

model = tf.keras.models.load_model(MODEL_PATH)

# Metrics from the final (augmented) model's run on the held-out test set —
# see the notebook's "Comparing Both Experiments" section for the full
# baseline-vs-augmented breakdown and the ROC curve.
TEST_METRICS = {
    "Test Accuracy": "89.90%",
    "Test Loss": "0.2768",
    "Sensitivity (Recall)": "95.38%",
    "Specificity": "80.77%",
    "NORMAL F1-score": "85.71%",
    "PNEUMONIA F1-score": "92.19%",
}


def predict_pneumonia(image):
    """Run one chest X-ray image through the model and return class
    probabilities plus a short human-readable result string."""
    if image is None:
        return None, "Please upload a chest X-ray image first."

    try:
        processed = image.convert("L").resize((IMG_SIZE, IMG_SIZE))
        img_array = np.array(processed, dtype=np.float32) / 255.0
        img_array = np.expand_dims(img_array, axis=(0, -1))  # -> (1, 128, 128, 1)

        start = time.perf_counter()
        prediction = model.predict(img_array, verbose=0)[0][0]
        inference_ms = (time.perf_counter() - start) * 1000

        probabilities = {
            "NORMAL": float(1 - prediction),
            "PNEUMONIA": float(prediction),
        }
        predicted_class = max(probabilities, key=probabilities.get)

        message = (
            f"Prediction: {predicted_class}\n"
            f"Inference time: {inference_ms:.2f} ms\n\n"
            "Academic demonstration only. Not intended for medical diagnosis."
        )
        return probabilities, message

    except Exception as exc:  # keep the UI alive on a bad/unexpected upload
        return None, f"Could not process this image: {exc}"


with gr.Blocks(title="Pneumonia Classification Using CNN") as demo:
    gr.Markdown("# Pneumonia Classification Using a Customized CNN")
    gr.Markdown(
        "Upload a chest X-ray image to classify it as **NORMAL** or **PNEUMONIA**. "
        "The model is a CNN trained from scratch (no pretrained backbone) on the "
        "Kaggle Chest X-ray Pneumonia dataset."
    )

    with gr.Row():
        image_input = gr.Image(type="pil", label="Upload Chest X-ray", sources=["upload"])
        prediction_output = gr.Label(label="Class Probabilities")

    result_text = gr.Textbox(label="Result", interactive=False)

    with gr.Row():
        classify_btn = gr.Button("Classify", variant="primary")
        clear_btn = gr.ClearButton([image_input, prediction_output, result_text])

    classify_btn.click(
        fn=predict_pneumonia,
        inputs=image_input,
        outputs=[prediction_output, result_text],
    )

    with gr.Accordion("Model performance on the test set", open=False):
        gr.Markdown(
            "\n".join(f"- **{k}:** {v}" for k, v in TEST_METRICS.items())
        )

    gr.Markdown(
        "**Disclaimer:** This application is for academic purposes only and "
        "must not be used for medical diagnosis or treatment decisions."
    )

if __name__ == "__main__":
    demo.launch()
