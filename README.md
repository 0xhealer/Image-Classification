<h1 align="center">Image Classification</h1>

A convolutional neural network (CNN) that sorts close-up photos of machined metal surfaces
into three classes by the process that finished them: **ground**, **shaped** and **turned**.
It is built with TensorFlow/Keras.

## Dataset

The images are 400x500 RGB photos stored in one folder per class:

```
train/
  ground/   309 images
  shaped/   333 images
  turned/   330 images
test/
  ground/    18 images
  shaped/    18 images
  turned/    18 images
```

- 20% of `train/` is held out for validation, with the same share taken from each class.
- `test/` is not used during training. It is only used once at the end to measure accuracy.

## Model

Each image is resized to 100x100 and its pixel values are scaled to 0–1.

| Layer        | Output shape  | Parameters |
| ------------ | ------------- | ---------: |
| Conv2D 3x3   | 100 x 100 x 32 |        896 |
| MaxPool2D    | 50 x 50 x 32   |          0 |
| Conv2D 3x3   | 50 x 50 x 32   |      9,248 |
| MaxPool2D    | 25 x 25 x 32   |          0 |
| Conv2D 3x3   | 25 x 25 x 64   |     18,496 |
| MaxPool2D    | 12 x 12 x 64   |          0 |
| Dropout 0.4  | 12 x 12 x 64   |          0 |
| Flatten      | 9216           |          0 |
| Dense (ReLU) | 128            |  1,179,776 |
| Dense (softmax) | 3           |        387 |

That is 1,208,803 parameters in total.

**Training settings:**
- Optimizer: Adam with a learning rate of 0.0001
- Loss: sparse categorical cross-entropy
- Batch size: 32
- Epochs: up to 500. Training stops early once validation loss hasn't improved for 20 epochs, and the best weights are kept.
- Augmentation (training images only): random rotation up to 30°, zoom up to 20%, shifts up to 10% and horizontal flips

## Requirements

- [Python](https://www.python.org/downloads/) 3.8 to 3.10. The pinned TensorFlow 2.11.1 does not support newer versions, and the pinned NumPy and scikit-learn do not support 3.7.
- pip

**Libraries:**
- [TensorFlow](https://www.tensorflow.org/) (it includes [Keras](https://keras.io/))
- [NumPy](https://numpy.org/)
- [OpenCV](https://opencv.org/)
- [scikit-learn](https://scikit-learn.org/stable/)
- [Matplotlib](https://matplotlib.org/)

## Installation

```console
git clone https://github.com/0xhealer/Image-Classification.git
cd Image-Classification
python -m venv .venv
```

Activate the environment:

```console
# Windows (PowerShell)
.venv\Scripts\Activate.ps1

# Linux / macOS
source .venv/bin/activate
```

Install the dependencies:

```console
pip install -r requirements.txt
```

## Usage

```console
python model.py
```

The script asks for two folders. Enter `train` for the training location and `test` for
the testing location, or give the paths to your own folders with the same layout.

**What it does:**
1. Prints the model summary.
2. Trains the model.
3. Shows the training and validation accuracy and loss curves.
4. Prints the test loss and accuracy, a confusion matrix, and the precision, recall and F1 score for each class.

## Development

The repo includes settings for [EditorConfig](https://editorconfig.org/), [Ruff](https://docs.astral.sh/ruff/)
(linting and formatting, configured in `pyproject.toml`) and [pre-commit](https://pre-commit.com/).

```console
pip install pre-commit ruff
pre-commit install
pre-commit run --all-files
```

A GitHub Actions workflow (`.github/workflows/update-license-year.yml`) updates the
copyright year in `LICENSE` every 1 January. It can also be started by hand from the Actions tab.

## Authors

- [@0xhealer](https://github.com/0xhealer)
- [@Sundays32](https://github.com/Sundays32)

## License

[MIT](LICENSE)
