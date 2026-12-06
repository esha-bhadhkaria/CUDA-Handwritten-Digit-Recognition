#ifndef NEURAL_NETWORK_CUH
#define NEURAL_NETWORK_CUH

// Host-side wrappers that launch CUDA kernels and exchange data with the GPU.
// Matrix dimensions follow row-major storage: A[M x K] * B[K x N] = C[M x N].
void matrixMultiply(const float* A, const float* B, float* C, int M, int N, int K);
void relu(const float* input, float* output, int size);

// Runs the two-layer network for a batch and returns hidden activations
// (after ReLU) and output probabilities to host memory.
void forwardPass(
    const float* input,
    const float* W1,
    const float* b1,
    const float* W2,
    const float* b2,
    float* hiddenOutput,
    float* probabilities,
    int batchSize
);

// Computes the Softmax + cross-entropy output gradient for each sample.
void calculateOutputGradient(
    const float* probabilities,
    const int* labels,
    float* gradients,
    int batchSize
);

// Applies one gradient-descent update to a host-side parameter array.
void updateParameters(float* parameters, const float* gradients, float learningRate, int size);

// Computes averaged gradients for both weight matrices and bias vectors.
void calculateGradients(
    const float* input,
    const float* hidden,
    const float* W2,
    const float* outputGradients,
    float* dW1,
    float* db1,
    float* dW2,
    float* db2,
    int batchSize
);

// Returns the mean cross-entropy loss for the supplied batch.
float calculateLoss(const float* probabilities, const int* labels, int batchSize);

#endif
