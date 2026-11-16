# CNN for MNIST Handwritten Digit Recognition

English | [简体中文](README.zh-CN.md)

[![Python](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](https://pytorch.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-f37626.svg)](https://jupyter.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A compact convolutional neural network for classifying handwritten digits in the MNIST dataset. The model reaches **99.41%** test accuracy after 12 epochs and **99.38%** at the end of a 50-epoch run. Everything lives in one Jupyter Notebook, so the full pipeline can be reviewed and reproduced by running all cells.

## Overview

MNIST contains 60,000 training images and 10,000 test images of handwritten digits (0–9), each 28×28 pixels in grayscale. It is small enough to train on a single GPU in minutes, yet it covers the complete workflow of an image classification project: data loading, normalization, model design, training, evaluation, and error analysis.

The notebook walks through this pipeline in order:

```mermaid
flowchart LR
    A[Download MNIST] --> B["Normalize<br/>mean 0.1307, std 0.3081"]
    B --> C["DataLoader<br/>batch size 2048"]
    C --> D["CNN<br/>3 conv blocks"]
    D --> E["Train 50 epochs<br/>Adam + StepLR"]
    E --> F["Evaluate<br/>accuracy, confusion matrix"]
    F --> G["Save weights<br/>best and final"]
    G --> H[Predict single images]
```

### Dataset

| Split | Images | Use |
| --- | --- | --- |
| Training | 60,000 | Parameter updates |
| Test | 10,000 | Evaluation only |

Images are converted to tensors and normalized with the MNIST channel statistics:

```python
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])
```

The dataset is downloaded automatically to `./data` on first run.

### Model

Three convolution blocks extract features, then two fully connected layers produce the class scores. Batch normalization keeps training stable at a relatively high learning rate, and dropout limits overfitting in the classifier.

| Stage | Configuration | Output shape |
| --- | --- | --- |
| Conv 1 | 1 → 32, 3×3, padding 1 | 32×28×28 |
| BN + ReLU + MaxPool | 2×2, stride 2 | 32×14×14 |
| Conv 2 | 32 → 64, 3×3, padding 1 | 64×14×14 |
| BN + ReLU + MaxPool | 2×2, stride 2 | 64×7×7 |
| Conv 3 | 64 → 128, 3×3, padding 1 | 128×7×7 |
| BN + ReLU + MaxPool | 2×2, stride 2 | 128×3×3 |
| Flatten + Dropout | 0.3 | 1152 |
| FC 1 + ReLU | 1152 → 256 | 256 |
| Dropout | 0.3 | 256 |
| FC 2 | 256 → 10 | 10 |

Total trainable parameters: about 0.39 M.

### Training setup

| Item | Value |
| --- | --- |
| Loss | Cross entropy |
| Optimizer | Adam, learning rate 0.001 |
| LR schedule | StepLR, ×0.1 every 10 epochs |
| Batch size | 2048 |
| Epochs | 50 |
| Mixed precision | Enabled when CUDA is available |
| Multi-GPU | `nn.DataParallel` when more than one GPU is present |

Each epoch prints training loss, training accuracy, test loss, test accuracy, and elapsed time. Whenever test accuracy improves, the weights are saved to `mnist_cnn_best.pth`.

### Results

Reference run on a Tesla T4:

| Metric | Value |
| --- | --- |
| Best test accuracy | 99.41% (epoch 12) |
| Final test accuracy | 99.38% (epoch 50) |
| Final test loss | 0.0188 |
| Training time | 5 min 11 s for 50 epochs |

Per-class scores on the test set are all at or above 0.99 precision and recall, so the remaining errors are spread thinly across the digit pairs.

The notebook also plots loss and accuracy curves and renders a 10×10 confusion matrix, which makes misclassified digit pairs easy to spot.

## Dependencies

| Package | Purpose |
| --- | --- |
| Python 3.11+ | Runtime |
| PyTorch | Model, training, mixed precision |
| torchvision | MNIST download and transforms |
| NumPy | Array operations and top-k sorting |
| Matplotlib | Sample grid, curves, confusion matrix |
| scikit-learn | Confusion matrix and classification report |
| Jupyter Notebook | Execution environment |

Install with pip:

```bash
pip install torch torchvision numpy matplotlib scikit-learn notebook
```

For GPU training, install the PyTorch build that matches your CUDA version. See the [PyTorch install guide](https://pytorch.org/get-started/locally/).

## Project Structure

```
CNN-MNIST/
├── CNN_mnist.ipynb    # Full pipeline: data, model, training, evaluation
├── README.md          # English documentation (primary)
├── README.zh-CN.md    # Chinese documentation
└── LICENSE            # MIT
```

Generated at runtime and not tracked by Git:

```
data/                  # MNIST files downloaded by torchvision
mnist_cnn_best.pth     # Weights with the highest test accuracy
mnist_cnn_model.pth    # Weights after the last epoch
```

## Usage

### 1. Clone the repository

```bash
git clone https://github.com/anjuxi/CNN-MNIST.git
cd CNN-MNIST
```

### 2. Install dependencies

```bash
pip install torch torchvision numpy matplotlib scikit-learn notebook
```

### 3. Run the notebook

```bash
jupyter notebook CNN_mnist.ipynb
```

Select **Run All**. The first run downloads MNIST into `./data`, trains for 50 epochs, saves the weights, and produces the plots and classification report. On CPU the run is considerably slower than on GPU, but it still completes.

A note on plotting: the notebook sets `SimHei` as the Matplotlib font so Chinese labels render correctly. On systems without that font, change the font name in the configuration cell or install a Chinese font, otherwise labels may appear as empty boxes.

### 4. Predict a single image

The notebook defines `predict_single_image`, which returns the predicted label, its confidence, and the full probability vector:

```python
pred_label, confidence, probs = predict_single_image(model, image, device)
```

`image` is a single tensor of shape `1×28×28`, for example `test_dataset[0][0]`. The function switches the model to evaluation mode and runs under `torch.no_grad()`. The final cells demonstrate this on five randomly selected test images and print the top-10 probabilities for each.

### 5. Load saved weights

```python
model = CNN()
model.load_state_dict(torch.load('mnist_cnn_best.pth', map_location=device))
model.to(device)
model.eval()
```

Because checkpoints are saved from `model.module` when `DataParallel` is active, the state dict keys are compatible with a plain `CNN` instance.

## Contributing

Issues and pull requests are welcome. If you report a bug, include the Python, PyTorch, and CUDA versions plus the full traceback. For changes to training behavior, describe the baseline result and the new result so the comparison is reproducible. Please keep the single-notebook layout; it is intentional.

## Contact

谙弆悕博士 (Ailan Anjuxi)

- Email: [anjuxi.ME@outlook.com](mailto:anjuxi.ME@outlook.com)
- SIP: [sip:anjuxi@sip.linphone.org](sip:anjuxi@sip.linphone.org)

## License

Released under the MIT License. See [LICENSE](LICENSE) for details.
