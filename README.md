# 🔢 MNIST Digit Recognition — MLP (PyTorch)

A Multilayer Perceptron (MLP) model built with PyTorch to recognize handwritten digits from the MNIST dataset.

---

## 📌 Problem Description

The goal of this project is to classify handwritten digits (0–9) using a Multilayer Perceptron (MLP). The model takes a $28 \times 28$ grayscale image of a handwritten digit as input, flattens it into a 784-dimensional vector, processes it through fully connected layers, and predicts the corresponding digit category (0 through 9).

---

## 📂 Dataset Link

The MNIST dataset is loaded automatically via PyTorch's `torchvision.datasets`.
- **Official Dataset Source & Documentation:** [Yann LeCun's MNIST Database](http://yann.lecun.com/exdb/mnist/)

---
## Data Preprocessing
As required, the dataset underwent the following preprocessing steps:
- **Conversion to Tensors:** Raw images were converted to PyTorch Tensors.
- **Normalization:** Image pixels were normalized to a range of $[-1, 1]$ using a mean of 0.5 and standard deviation of 0.5.
- **Data Partitioning:** The dataset is partitioned into 60,000 training samples and 10,000 testing samples

---

## 🧪 Results (Comparison Table)

Two experiments were conducted to evaluate model performance by adjusting structural depth, hidden unit counts, and the learning rate. Both models were trained and monitored over 5 epochs:

| Metric | Experiment 1 (Baseline) | Experiment 2 (Bigger Model) |
| :--- | :--- | :--- |
| **Architecture Layout** | 2 Hidden Layers (256 ➔ 128) | 3 Hidden Layers (512 ➔ 256 ➔ 128) |
| **Learning Rate** | 0.001 | 0.01 |
| **Activation Function** | ReLU | ReLU |
| **Final Train Loss** | 0.0754 | 0.2323 |
| **Final Test Loss** | 0.0961 | 0.2121 |
| **Final Train Accuracy** | 97.59% | 93.64% |
| **Final Test Accuracy** | **96.92%** | **94.04%** |

### Discussion:
- **Experiment 1** achieved the highest accuracy (**96.92%**) and successfully minimized test loss down to **0.0961**.
- **Experiment 2** performed worse, stabilizing at a lower accuracy (**94.04%**) with a higher loss (**0.2121**). This demonstrates that setting the learning rate excessively high (`0.01`) combined with a wider architecture can disrupt convergence and lead to unstable optimization behavior.

---

##  Instructions for Running the Project

### Prerequisites
Ensure you have Python installed along with the required libraries:
```bash
pip install torch torchvision matplotlib