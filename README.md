# TensorForge

A high-performance, lightweight tensor computation library for C++17 with built-in reverse-mode automatic differentiation, neural network layers, optimizers, and training utilities. Zero external dependencies.

---

## Features

### Core Tensor Operations
- **N-dimensional tensors** with strided memory layout, zero-copy views, reshape, squeeze, unsqueeze
- **Flexible data types** with `DType::Float32`, `Float64`, `Int32`, `Int64` support and dtype conversion (`to_dtype`, `to_float32`, `to_float64`)
- **Rich factory methods**: `zeros`, `ones`, `full`, `arange`, `linspace`, `logspace`, `eye`, `empty`, `scalar`, `rand_like`, `randn_like`
- **Element-wise operations**: 40+ ops including arithmetic, trigonometric, activation functions (ReLU, GELU, SiLU, Mish, Softplus)
- **Comparison operators**: `eq`, `ne`, `gt`, `lt`, `ge`, `le`, `maximum`, `minimum`
- **Logical operations**: `logical_and`, `logical_or`, `logical_not`, `logical_xor`, `isnan`, `isinf`, `isfinite`
- **Rounding**: `floor`, `ceil`, `round`
- **Conditional**: `where` (ternary select), `fma` (fused multiply-add)

### Automatic Differentiation
- **Reverse-mode autograd** with computation graph tracking
- **20+ differentiable operations**: add, sub, mul, div, matmul, exp, log, tanh, sigmoid, relu, sqrt, abs, pow, sum, mean
- **Iterative topological sort** to avoid stack overflow on deep graphs
- **Gradient accumulation** for leaf tensors with `.backward()` API

### Neural Network Layers (`tf::nn`)
- **Dense layers**: `Linear` (fully connected with optional bias)
- **Activations**: `ReLU`, `Sigmoid`, `Tanh`, `LeakyReLU`, `ELU`
- **Normalization**: `BatchNorm1d`, `LayerNorm`, `RMSNorm`
- **Regularization**: `Dropout`
- **Convolution**: `Conv1d` with configurable stride and padding
- **Pooling**: `MaxPool1d`, `AvgPool1d`
- **Sequence models**: `GRUCell` (gated recurrent unit)
- **Attention**: `MultiHeadAttention` (scaled dot-product, multi-head)
- **Embedding**: lookup table for discrete token indices
- **Containers**: `Sequential` model with parameter aggregation and train/eval modes
- **Utilities**: `Softmax`, `LogSoftmax`, `Flatten`

### Optimizers (`tf::optim`)
- **SGD** with momentum and weight decay
- **Adam** with bias correction and optional weight decay
- **AdamW** with decoupled weight decay (Loshchilov & Hutter, 2019)
- **StepLR** learning rate scheduler

### Loss Functions (`tf::loss`)
- **Regression**: MSE, MAE, Huber, Smooth L1
- **Classification**: Binary Cross-Entropy, Cross-Entropy (with log-softmax), Hinge, Focal Loss
- **Distribution**: KL Divergence, Cosine Similarity
- **Regularization**: Label Smoothing Cross-Entropy

### Training Utilities (`tf::training`)
- **Gradient clipping**: by norm and by value
- **Learning rate schedulers**: CosineAnnealingLR, ExponentialLR, WarmupLR, ReduceOnPlateau, OneCycleLR, CyclicLR, PolynomialLR
- **Metrics**: accuracy, binary accuracy, MSE, MAE, R-squared, top-k accuracy
- **Early stopping** with patience and minimum delta

### Linear Algebra (`tf::linalg`)
- **Matrix operations**: matmul, matvec, outer product, dot product, transpose
- **Batch operations**: bmm (batch matrix multiply), matmul_nt (A @ B^T)
- **Decompositions**: LU (with partial pivoting), Cholesky, QR, Eigenvalue (Jacobi)
- **Solvers**: linear system solve (via LU), matrix inverse, determinant
- **Advanced**: matrix power, Kronecker product, cross product, diagonal extraction
- **Norms**: Frobenius norm, spectral norm

### Signal Processing (`tf::window`)
- **Window functions**: Hann, Hamming, Blackman, Bartlett, Kaiser (with configurable beta)

### Distance Functions (`tf::distance`)
- **Pairwise**: `cdist` (all-pairs distance matrix), `pdist` (condensed pairwise)
- **Point-to-point**: Euclidean, Manhattan, Chebyshev
- **Configurable p-norm** (Minkowski distance) for cdist and pdist

### Interpolation (`tf::interpolate`)
- **1D interpolation**: `interp` (piecewise linear with boundary clamping)
- **Linear interpolation**: `lerp` with scalar or per-element weights
- **Tensor linspace**: `linspace_tensor` for element-wise interpolation between tensors

### Statistics (`tf::stats`)
- Variance, standard deviation, covariance, correlation
- Histogram computation

### Data Loading (`tf::data`)
- **DataLoader** with batching, shuffling, and iteration
- **Train/test split** with configurable ratio

### Random (`tf::random`)
- `randn`, `rand`, `randint` tensor factories
- **Initialization schemes**: Kaiming (uniform/normal), Xavier (uniform/normal)
- Shuffle, Bernoulli sampling
- Reproducible results with `manual_seed`

### Memory Management
- **Size-class memory pool** inspired by tcmalloc with free lists and cache hit tracking
- **Arena allocator** with bump-pointer allocation for batch operations

### Serialization
- Binary save/load for tensors
- Tensor dictionaries for model checkpointing
- CSV export

---

## Building

### Requirements
- C++17 compatible compiler (GCC 7+, Clang 5+, MSVC 2017+)
- CMake 3.16 or higher
- No external dependencies

### Build from source
```bash
git clone <repository-url>
cd TensorForge
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j$(nproc)
```

### Running Tests
```bash
cd build
ctest --output-on-failure
```

### Running Benchmarks
```bash
cd build
./benchmark
```

---

## Quick Start

### Creating Tensors
```cpp
#include <tensorforge/tensorforge.hpp>
using namespace tf;

// Basic creation
Tensor zeros = Tensor::zeros({3, 4});          // 3x4 zeros
Tensor ones = Tensor::ones({2, 2});            // 2x2 ones
Tensor filled = Tensor::full({3}, 3.14f);      // [3.14, 3.14, 3.14]
Tensor range = Tensor::arange(0, 10, 2);       // [0, 2, 4, 6, 8]
Tensor lin = Tensor::linspace(0, 1, 5);        // [0, 0.25, 0.5, 0.75, 1]
Tensor logs = Tensor::logspace(0, 3, 4);       // [1, 10, 100, 1000]
Tensor eye = Tensor::eye(3);                   // 3x3 identity

// From data
Tensor data = Tensor::from_vector({1, 2, 3, 4, 5, 6}, {2, 3});

// Random tensors
manual_seed(42);
Tensor normal = randn({3, 4});                 // standard normal
Tensor uniform = rand({3, 4});                 // uniform [0, 1)
Tensor like_a = Tensor::rand_like(data);       // same shape as data
```

### Element-wise Operations
```cpp
Tensor a = Tensor::from_vector({1, 2, 3, 4}, {2, 2});
Tensor b = Tensor::from_vector({5, 6, 7, 8}, {2, 2});

// Arithmetic
Tensor c = a + b;           // element-wise addition
Tensor d = a * b;           // element-wise multiplication
Tensor e = tf::pow(a, 2.0f);  // square each element

// Activations
Tensor r = tf::relu(a);
Tensor s = tf::sigmoid(a);
Tensor g = tf::gelu(a);

// Logical
Tensor mask = tf::gt(a, b);           // comparison
Tensor finite = tf::isfinite(a);      // NaN/Inf check
Tensor logic = tf::logical_and(mask, finite);
```

### Automatic Differentiation
```cpp
Tensor x = Tensor::from_vector({1, 2, 3, 4}, {2, 2});
x.set_requires_grad(true);

Tensor w = Tensor::from_vector({0.5f, -0.5f, 0.3f, -0.3f}, {2, 2});
w.set_requires_grad(true);

// Forward pass with autograd
Tensor y = autograd::matmul(x, w);
Tensor loss = autograd::mean(autograd::square(y));

// Backward pass
loss.backward();

// Access gradients
std::cout << "dL/dw = " << w.grad() << std::endl;
```

### Training a Neural Network
```cpp
// Build model
auto model = std::make_shared<nn::Sequential>(
    std::make_shared<nn::Linear>(4, 16),
    std::make_shared<nn::ReLU>(),
    std::make_shared<nn::BatchNorm1d>(16),
    std::make_shared<nn::Dropout>(0.2f),
    std::make_shared<nn::Linear>(16, 8),
    std::make_shared<nn::ReLU>(),
    std::make_shared<nn::Linear>(8, 2)
);

// Optimizer
auto params = model->parameters();
optim::Adam optimizer(params, 1e-3f);

// Training loop
Tensor inputs = randn({32, 4});
Tensor targets = Tensor::zeros({32, 2});

for (int epoch = 0; epoch < 100; ++epoch) {
    optimizer.zero_grad();

    Tensor output = model->forward(inputs);
    Tensor loss_val = loss::mse_loss(output, targets);

    loss_val.backward();
    optimizer.step();
}

// Switch to eval mode (disables dropout)
model->eval();
```

### DataLoader
```cpp
Tensor X = randn({1000, 4});
Tensor y = randn({1000, 1});

data::DataLoader loader(X, y, /*batch_size=*/32, /*shuffle=*/true);

while (loader.has_next()) {
    auto batch = loader.next();
    // batch.data: [32, 4]
    // batch.target: [32, 1]
}
loader.reset(); // re-shuffle for next epoch
```

### Linear Algebra
```cpp
Tensor A = Tensor::from_vector({1, 2, 3, 4}, {2, 2});
Tensor B = Tensor::from_vector({5, 6, 7, 8}, {2, 2});

Tensor C = matmul(A, B);        // matrix multiply
Tensor At = transpose(A);       // transpose
float d = det(A);               // determinant
Tensor Ainv = inverse(A);       // inverse
Tensor L = cholesky(A);         // Cholesky decomposition

auto [Q, R] = qr(A);            // QR decomposition
auto [vals, vecs] = eig_symmetric(A); // eigendecomposition
```

### Signal Processing
```cpp
Tensor win = hann_window(1024);
Tensor kaiser = kaiser_window(1024, 8.0f);
```

### Distance Computation
```cpp
Tensor points1 = randn({100, 3});  // 100 points in 3D
Tensor points2 = randn({50, 3});   // 50 points in 3D

Tensor dists = distance::cdist(points1, points2);  // [100, 50]
Tensor condensed = distance::pdist(points1);        // [4950]

float d = distance::euclidean(points1.reshape({300}),
                               points2.reshape({300}).clone());
```

### Interpolation
```cpp
Tensor xp = Tensor::from_vector({0, 1, 2, 3}, {4});
Tensor fp = Tensor::from_vector({0, 1, 4, 9}, {4});
Tensor x = Tensor::linspace(0, 3, 100);

Tensor y = interp(x, xp, fp);  // piecewise linear interpolation
Tensor mid = lerp(a, b, 0.5f); // midpoint between tensors
```

---

## API Reference

### Tensor Class (`tf::Tensor`)

| Method | Description |
|---|---|
| `Tensor(shape, dtype)` | Construct zero-initialized tensor |
| `zeros(shape)` | All zeros |
| `ones(shape)` | All ones |
| `full(shape, val)` | Filled with val |
| `arange(start, end, step)` | Range of values |
| `linspace(start, end, steps)` | Evenly spaced values |
| `logspace(start, end, steps, base)` | Logarithmically spaced values |
| `eye(n)` | Identity matrix |
| `empty(shape)` | Uninitialized storage |
| `from_vector(data, shape)` | From std::vector |
| `scalar(val)` | 0-dimensional tensor |
| `rand_like(other)` | Uniform random, same shape |
| `randn_like(other)` | Normal random, same shape |
| `to_dtype(dtype)` | Convert dtype |
| `reshape(shape)` | Reshape (zero-copy view) |
| `flatten()` | Flatten to 1D |
| `squeeze()` / `unsqueeze(axis)` | Remove/add size-1 dims |
| `clone()` | Deep copy |
| `backward()` | Backpropagation |
| `allclose(other, rtol, atol)` | Approximate equality |

### Operations (`tf::ops`)

| Function | Description |
|---|---|
| `add`, `sub`, `mul`, `div` | Arithmetic (tensor-tensor and tensor-scalar) |
| `pow`, `sqrt`, `exp`, `log`, `log2` | Power and exponential |
| `sin`, `cos`, `tanh` | Trigonometric |
| `sigmoid`, `relu`, `gelu`, `silu`, `mish` | Activation functions |
| `abs`, `sign`, `reciprocal`, `square` | Unary operations |
| `clamp`, `floor`, `ceil`, `round` | Rounding |
| `where`, `fma` | Conditional and fused operations |
| `logical_and/or/not/xor` | Logical operations |
| `isnan`, `isinf`, `isfinite` | Value checks |

### Reductions (`tf::reduce`)

| Function | Description |
|---|---|
| `sum`, `mean`, `max`, `min`, `prod` | Full reductions |
| `sum(axis)`, `mean(axis)`, etc. | Axis reductions |
| `argmax`, `argmin` | Index of extremes |
| `norm(p)` | Lp norm |
| `all`, `any`, `count_nonzero` | Logical reductions |
| `cumsum`, `cumprod` | Cumulative operations |
| `topk(k)` | Top-k values and indices |

### Linear Algebra (`tf::linalg`)

| Function | Description |
|---|---|
| `matmul`, `bmm`, `matmul_nt` | Matrix multiplication |
| `lu`, `cholesky`, `qr`, `eig_symmetric` | Decompositions |
| `solve`, `inverse`, `det` | Linear system solving |
| `kron`, `cross`, `diag`, `matrix_power` | Advanced operations |

---

## Performance Notes

- All tensor data is stored as contiguous `float` arrays for cache-friendly access
- Matrix multiplication uses naive O(n^3) — suitable for small-to-medium tensors
- Memory pool reduces allocation overhead with size-class free lists
- Arena allocator provides O(1) allocation for batch operations
- Autograd uses iterative topological sort to avoid stack overflow on deep graphs
- Compiler optimizations (`-O2`) are enabled by default

---

## Project Structure

```
TensorForge/
  include/tensorforge/     Public headers
    tensor.hpp             Core tensor class
    ops.hpp                Element-wise operations
    reduce.hpp             Reduction operations
    linalg.hpp             Linear algebra
    autograd.hpp           Automatic differentiation
    nn.hpp                 Neural network layers
    optimizer.hpp          Optimizers
    loss.hpp               Loss functions
    training.hpp           Training utilities
    random.hpp             Random number generation
    window.hpp             Signal processing windows
    distance.hpp           Distance functions
    interpolate.hpp        Interpolation functions
    dataloader.hpp         Data loading
    serialize.hpp          Serialization
    memory_pool.hpp        Memory management
    tensorforge.hpp        All-in-one include
  src/                     Implementation files
  tests/                   Unit and integration tests
  environment/             Dockerfile
```

---

## License

MIT
