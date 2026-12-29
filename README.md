# RustML

RustML is an experimental, native Rust machine-learning framework. This repository
starts with `rustml-core`, a dependency-free CPU tensor engine.

## Requirements

- Rust stable toolchain
- Cargo

## Build and test

```bash
cargo test --workspace
```

## Run the matrix multiplication example

```bash
cargo run -p rustml-core --example matrix_multiplication
```

## Current capabilities

- Contiguous row-major `f32` storage
- Tensor construction from data
- Zero-filled and one-filled tensors
- Shape and data inspection
- Element-wise addition and multiplication
- Two-dimensional matrix multiplication
- Shape validation and checked tensor-size calculation

## Current limitations

This is an intentionally small first milestone, not yet a full ML framework.
Broadcasting, indexing, reshaping, reductions, transposition, automatic
differentiation, optimizers, neural-network layers, serialization and GPU
execution are not implemented yet.

The tensor engine currently rejects zero-sized dimensions. Scalars can be
represented using an empty shape and one data element, although scalar-specific
operations have not yet been added.

## Design direction

The first implementation prioritizes understandable, testable CPU operations.
Later milestones can introduce explicit strides, views, broadcasting,
autograd, graph execution, parallel CPU kernels and accelerator backends.
