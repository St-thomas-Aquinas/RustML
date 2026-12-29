# RustML

A native Rust machine-learning framework built from the ground up.

## Current status

The `rustml-core` crate contains the initial CPU tensor engine:

- Tensor creation and shape validation
- Zero and one initialization
- Elementwise addition and multiplication
- 2D matrix multiplication
- Tensor reshape
- Unit tests for valid and invalid operations

## Requirements

- Rust stable toolchain
- Cargo

## Run tests

From the repository root:

```bash
cargo test --workspace
```

## Run the matrix multiplication example

```bash
cargo run -p rustml-core --example matrix_multiplication
```

## Run the reshape example

```bash
cargo run -p rustml-core --example reshape
```

## Design notes

The initial implementation uses contiguous, row-major `f32` storage in `Vec<f32>`.
Reshape preserves element order and currently clones the underlying data. A future
storage/stride design can make compatible reshapes zero-copy.
