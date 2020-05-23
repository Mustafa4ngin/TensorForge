# TensorForge

A high-performance, lightweight tensor computation library for C++17 with built-in reverse-mode automatic differentiation.

## Features

- **N-dimensional tensors** with strided memory layout and zero-copy views
- **Automatic differentiation** via reverse-mode (backpropagation) computation graph
- **Broadcasting** with NumPy-compatible shape semantics
- **Linear algebra** including matrix multiply, LU decomposition, inverse, determinant
- **Neural network layers** (Linear, ReLU, Sigmoid, Softmax, Dropout, BatchNorm)
- **Optimizers** (SGD with momentum, Adam with weight decay)
- **Loss functions** (MSE, Cross-Entropy, Huber)
- **Custom memory management** with arena allocator and size-class memory pool
- **Zero external dependencies** — pure C++17, no Eigen/BLAS/LAPACK required
- **Serialization** for saving and loading tensors

## Building

```bash
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j$(nproc)
```

## Running Tests

```bash
cd build
ctest --output-on-failure
```

## Quick Example

```cpp
#include <tensorforge/tensor.hpp>
#include <tensorforge/autograd.hpp>
#include <tensorforge/nn.hpp>
#include <tensorforge/optimizer.hpp>

using namespace tf;

// Simple gradient descent
Tensor x = Tensor::randn({3, 4});
x.set_requires_grad(true);

Tensor w = Tensor::randn({4, 2});
w.set_requires_grad(true);

Tensor y = tf::matmul(x, w);
Tensor loss = tf::mean(y * y);

loss.backward();
// w.grad() now contains dloss/dw
```

## Project Structure

```
include/tensorforge/   — Public headers
src/                   — Implementation files
tests/                 — Unit and integration tests
environment/           — Dockerfile for containerized builds
```

## Modules

| Module | Description |
|---|---|
| `tensor` | N-dimensional array with strided layout, factory methods, autograd |
| `ops` | 40+ element-wise operations including activations and comparisons |
| `reduce` | Sum, mean, max, argmax, norm, topk with axis support |
| `linalg` | Matmul, LU decomposition, Cholesky, inverse, determinant, solve |
| `broadcast` | NumPy-compatible broadcasting for binary operations |
| `autograd` | Reverse-mode automatic differentiation with 20+ differentiable ops |
| `nn` | Neural network layers: Linear, ReLU, Sigmoid, Softmax, Dropout, BatchNorm, Sequential |
| `optimizer` | SGD (momentum), Adam (bias correction), StepLR scheduler |
| `loss` | MSE, MAE, Huber, BCE, Cross-Entropy, Hinge, Cosine Similarity |
| `random` | randn, rand, Kaiming/Xavier init, shuffle, bernoulli |
| `serialize` | Binary save/load, tensor dictionaries, CSV export |
| `memory_pool` | Size-class allocator and arena for efficient tensor allocation |

## License

MIT
