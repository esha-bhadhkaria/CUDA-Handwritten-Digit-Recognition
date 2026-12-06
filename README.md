# GPU-Accelerated Handwritten Digit Recognition Using Custom CUDA Kernels

A handwritten digit classification system built using **C++ and custom NVIDIA CUDA kernels**, implementing the forward pass, backpropagation and parameter updates of a neural network on the GPU.

## 1. Project Overview

This project implements a handwritten digit recognition system using a fully connected Multi-Layer Perceptron (MLP) neural network accelerated with custom NVIDIA CUDA kernels.

It uses the MNIST dataset, consisting of grayscale images of handwritten digits from 0 to 9, each with a resolution of 28 × 28 pixels.

The primary objective is to implement the core operations of neural network training using custom CUDA kernels rather than relying on high-level deep learning frameworks.

## 2. Development Environment and Technologies

**Development and execution environment:** Google Colab with an NVIDIA GPU runtime.

| Technology | Purpose |
|---|---|
| C++17 | Host-side implementation and training loop |
| CUDA C++ | Custom GPU kernel implementation |
| Python | Dataset downloading and preprocessing |
| NumPy | Image and label processing |
| NVIDIA GPU | Parallel execution of CUDA kernels |
| Make | Build automation |

The project is compiled using NVIDIA's CUDA compiler (`nvcc`).

## 3. Neural Network Architecture

The model uses a fully connected neural network with the following architecture:

| Layer | Neurons | Activation |
|---|---:|---|
| Input | 784 | None |
| Hidden | 128 | ReLU |
| Output | 10 | Softmax |

Each 28 × 28 input image is flattened into a vector of 784 normalized pixel values.

The hidden layer extracts intermediate features using ReLU activation. The output layer produces probabilities for the ten digit classes using Softmax. The class with the highest probability is selected as the prediction.

## 4. Custom CUDA Implementation

The core neural network operations are implemented using custom CUDA kernels.

**Forward Propagation**
- Matrix multiplication for the input-to-hidden and hidden-to-output layers.
- Bias addition.
- ReLU activation for the hidden layer.
- Softmax for output probability calculation.

**Backpropagation**
- Output gradient calculation using predicted probabilities and target labels.
- Hidden layer gradient calculation.
- Weight gradient calculation for both layers.
- Bias gradient calculation.

**Parameter Updates and Loss**
- Weight and bias updates using gradient descent.
- Cross-entropy loss calculation.

The C++ host code manages GPU memory allocation, CPU-GPU data transfers, kernel launches and synchronization.

The implementation uses custom CUDA kernels for these operations instead of external neural network or GPU computing libraries.

## 5. Dataset

The project uses the [MNIST handwritten digit dataset](https://storage.googleapis.com/cvdf-datasets/mnist/).

| Dataset | Number of Images |
|---|---:|
| Training | 60,000 |
| Testing | 10,000 |

Each image is:
- 28 × 28 pixels
- Grayscale
- Classified into one of ten digit classes (0–9)

Dataset downloading and preprocessing are handled by `src/dataset.py`.

The preprocessing pipeline:
1. Downloads the original MNIST image and label files.
2. Extracts images and labels from compressed files.
3. Flattens images into 784-dimensional vectors.
4. Normalizes pixel values to the range [0, 1].
5. Saves images and labels as binary files for the C++ program.

Generated dataset files:

```text
dataset/
├── X_train.bin
├── y_train.bin
├── X_test.bin
└── y_test.bin
```

## 6. Project Structure

```text
CUDA-Handwritten-Digit-Recognition/
│
├── include/
│   ├── data_loader.h
│   └── neural_network.cuh
│
├── src/
│   ├── data_loader.cpp
│   ├── dataset.py
│   ├── main.cpp
│   └── neural_network.cu
│
├── Makefile
├── README.md
├── dataset/       (generated)
└── results/       (generated)
```

| File | Responsibility |
|---|---|
| `dataset.py` | Downloads and preprocesses MNIST |
| `data_loader.cpp` | Loads binary image and label data |
| `main.cpp` | Initializes, trains, saves and evaluates the model |
| `neural_network.cu` | Implements CUDA kernels and neural network operations |
| `neural_network.cuh` | Declares neural network functions |
| `Makefile` | Compiles the C++ and CUDA source files |

## 7. Requirements

- NVIDIA GPU with CUDA support
- NVIDIA CUDA Toolkit and `nvcc`
- C++17-compatible compiler
- Python 3
- NumPy

Install NumPy:

```bash
pip install numpy
```

Verify CUDA availability:

```bash
nvcc --version
nvidia-smi
```

## 8. How to Run

Run the following commands from the project root directory.

**Step 1: Generate the dataset**

```bash
python src/dataset.py
```

This downloads and preprocesses MNIST and generates the required binary files inside `dataset/`.

**Step 2: Create the results directory**

```bash
mkdir -p results
```

**Step 3: Compile the project**

```bash
make
```

The Makefile uses `nvcc` to compile the C++ and CUDA source files and generates the `digit_recognition` executable.

**Step 4: Run the program**

```bash
./digit_recognition
```

The program:
- Trains the neural network for five epochs.
- Saves the trained model weights.
- Reloads the saved weights.
- Performs a sample prediction on a test image.
- Evaluates training and testing accuracy.

The trained model is saved at:

```text
results/model_weights.bin
```

## 9. Training Configuration

| Parameter | Value |
|---|---:|
| Training samples | 60,000 |
| Testing samples | 10,000 |
| Input neurons | 784 |
| Hidden neurons | 128 |
| Output neurons | 10 |
| Batch size | 32 |
| Epochs | 5 |
| Learning rate | 0.01 |
| Random seed | 42 |

The model is trained using mini-batch gradient descent with a batch size of 32.

## 10. Results

The model was successfully trained for five epochs.

### Training Loss

| Epoch | Average Loss |
|---|---:|
| 1 | 0.631176 |
| 2 | 0.333290 |
| 3 | 0.284868 |
| 4 | 0.254880 |
| 5 | 0.232223 |

The decreasing loss across epochs indicates that the model progressively reduced its prediction error during training.

### Model Accuracy

| Metric | Result |
|---|---:|
| Training accuracy | 93.7317% |
| Testing accuracy | 93.6899% |
| Accuracy difference | 0.0418 percentage points |

**Evaluation note:** Testing accuracy was calculated over 9,984 images, using complete batches of 32. The remaining 16 images were not included in the evaluation.

### Sample Prediction

```text
Actual digit: 7
Predicted digit: 7
```

## 11. Challenges and Learning Outcomes

- **CUDA Kernel Development:** Implementing neural network operations using custom CUDA kernels provided practical experience with GPU parallelism and thread indexing.
- **GPU Memory Management:** Managing device memory allocation, data transfers and synchronization between CPU and GPU.
- **Neural Network Implementation:** Implementing forward propagation, backpropagation, gradient calculations and parameter updates without relying on high-level deep learning frameworks.
- **Model Training and Evaluation:** Working with mini-batch gradient descent, cross-entropy loss and accuracy evaluation on unseen data.
- **C++ and CUDA Integration:** Combining host-side C++ code with GPU kernels to build a complete neural network training pipeline.

## 12. Conclusion

This project demonstrates a handwritten digit recognition system implemented using C++ and custom NVIDIA CUDA kernels.

The neural network achieved approximately **93.69% testing accuracy** on the MNIST dataset after five training epochs.

Beyond the classification task, the project provided practical experience in CUDA programming, GPU memory management, parallel computation and implementing neural network training operations from scratch.
