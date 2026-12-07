# Pneumonia Classification Using Customized CNN

**Human Disease Classification Using Customized CNN — 90-Minute Hands-on Lab**

Erkhan Aliev · Student ID 56426

## Project Description
This project develops a customized Convolutional Neural Network (CNN) — built from
scratch, no pretrained backbone — to classify chest X-ray images into two categories:
- NORMAL
- PNEUMONIA

The application uses TensorFlow/Keras for model development and Gradio for the web
interface, following the assignment brief's architecture, evaluation and deployment
requirements.

## Technologies Used
- Python
- TensorFlow / Keras
- CNN
- NumPy / Pandas
- Pillow
- Matplotlib
- Scikit-learn
- Gradio
- Google Colab

## Model Architecture
- Input: 128 × 128 × 1 grayscale image
- Conv2D: 32 filters → MaxPooling
- Conv2D: 64 filters → MaxPooling
- Conv2D: 128 filters → MaxPooling
- Flatten → Dropout (0.5)
- Dense: 128 neurons (ReLU)
- Output: 1 neuron, Sigmoid

Two experiments are trained with this same architecture so the effect of data
augmentation can be measured directly:
1. **Baseline** — trained on the raw training images.
2. **Augmented** — trained with rotation/shift/zoom/horizontal-flip applied to the
   training set only, to target the brief's objective of reducing overfitting and
   improving generalization.

## Final Test Results

Both experiments were retrained from scratch on this run (dataset pulled fresh from
Kaggle, trained on a Colab T4 GPU), so the exact numbers differ run-to-run — this is
normal for a CNN trained for only 10 epochs.

| Metric | Baseline | Augmented (final) |
|---|---:|---:|
| Test Accuracy | 76.60% | **86.70%** |
| Test Loss | 1.1549 | **0.3639** |
| NORMAL Precision | 96.81% | 93.64% |
| PNEUMONIA Precision | 73.02% | 84.04% |
| Sensitivity (Recall) | 99.23% | 97.18% |
| Specificity | 38.89% | **69.23%** |
| NORMAL F1-score | 55.49% | **79.61%** |
| PNEUMONIA F1-score | 84.13% | 90.13% |
| ROC-AUC | — | **0.9533** |
| Model size | ~37.9 MB | ~37.9 MB |
| Inference time (per image) | ~106 ms | ~106 ms (same architecture) |

**Reading these side by side is the point:** the baseline has very high sensitivity
but very poor specificity (38.89%) — it's heavily biased toward predicting
PNEUMONIA, which inflates recall on the majority class while missing most NORMAL
cases. Augmentation nearly doubles specificity (38.89% → 69.23%) and brings NORMAL's
F1-score up by 24 points, at only a small cost to sensitivity. That's exactly the
"reduce overfitting / improve generalization" effect the brief asks for — the
augmented model is deployed in the Gradio app.

The notebook's "Comparing Both Experiments" section reproduces this table live from
the training run, plus the ROC curve for the augmented model.

## What I Changed / Added
To go through the pipeline step by step rather than just reusing it as-is:
- Renamed the notebook to `Human_Disease_Classification_CNN.ipynb` and added
  markdown explanations before each stage (setup, dataset access, preprocessing
  choices, architecture rationale, class-imbalance handling, the baseline-vs-
  augmentation experiment design, and deployment).
- Switched dataset loading from Google-Drive-mount to the **Kaggle API** directly
  (`kaggle datasets download ...`) — Drive mounting was failing with Colab's
  `credential propagation was unsuccessful` error, and pulling straight from Kaggle
  is simpler and more reproducible anyway for a dataset that's public there.
- Added a **baseline vs. augmented results comparison table** and an **ROC-AUC
  curve** for the final model — an extra evaluation metric beyond what the brief
  requires, useful because accuracy alone can be misleading on an imbalanced
  medical dataset.
- Added the training-curve plot for the augmented model (the original only plotted
  it for the baseline), so the overfitting comparison the brief asks for is actually
  visible for both runs.
- Every figure (sample images, both training-curve plots, both confusion matrices,
  the ROC curve) is now saved as a PNG via `plt.savefig(...)`, not just shown inline.
- Added a "Model performance on the test set" panel inside the Gradio app itself,
  and wrapped the prediction function in error handling so a bad upload doesn't
  crash the interface.

## Project Files
- `Human_Disease_Classification_CNN.ipynb` — Google Colab notebook (data loading,
  preprocessing, both CNN experiments, evaluation, Gradio app)
- `app.py` — standalone Gradio web application
- `requirements.txt` — Python dependencies for running `app.py`
- `pneumonia_cnn_augmented.keras` — trained model (not committed here; see below)

## Web Application
The application allows users to upload chest X-ray images and view predicted
classes and probability scores, plus the model's recorded test-set performance.

## Trained Model
At ~38 MB, `pneumonia_cnn_augmented.keras` is too large for GitHub's drag-and-drop
file uploader (25 MB limit), so it's attached to this repository's **Releases**
page instead (Releases support files up to 2 GB with no extra tooling). To run
`app.py` locally:
1. Download `pneumonia_cnn_augmented.keras` from the Releases page of this repo
   (or re-run the notebook to produce it yourself).
2. Place it in the same directory as `app.py`.
3. `pip install -r requirements.txt && python app.py`

## Disclaimer
This project is intended solely for academic and research purposes. It is not
clinically validated and must not be used for medical diagnosis or treatment
decisions.
