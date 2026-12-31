<div align="center">

# Primaris

**A dependency-free, bounded foundation for `#![no_std]` numerical Rust**

[![Rust 2021](https://img.shields.io/badge/rust-2021-orange?logo=rust)](Cargo.toml)
[![no_std](https://img.shields.io/badge/environment-no__std-8A2BE2)](src/lib.rs)
[![Dependencies](https://img.shields.io/badge/dependencies-zero-2ea44f)](Cargo.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-2ea44f)](LICENSE)

</div>

> Primaris supplies the numerical, tensor, signal, scratch-memory and
> cryptographic building blocks used by the surrounding hardware workspace.

## Contents

- [What Primaris is](#what-primaris-is)
- [Capabilities](#capabilities)
- [Public API](#public-api)
- [Module map](#module-map)
- [Memory and safety model](#memory-and-safety-model)
- [Using Primaris](#using-primaris)
- [Development](#development)
- [Project documents](#project-documents)
- [Publishing](#publishing)
- [License](#license)

## What Primaris is

Primaris is a Rust 2021 library compiled with `#![no_std]`. It is intended for
firmware, bare-metal, embedded, kernel-adjacent and other environments where
the standard library, an operating-system allocator and external dependencies
are unavailable or undesirable.

The crate favours explicit caller-owned buffers, bounded data structures,
deterministic error paths and reusable primitives. It does not open files,
spawn threads, access devices or provide an operating-system abstraction.

## Capabilities

| Area | Included functionality |
| --- | --- |
| Numeric types | `F32`, `F64`, `F16`, `BF16`, `TF32`, `E4M3`, `E5M2`, `DType`, `Layout` |
| Math | elementwise operations, exponentials, logarithms, powers, roots, rounding and trigonometry |
| Activations | identity, ReLU, sigmoid, softmax and activation validation |
| Tensors | views, layouts, dense and sparse representations, lazy/shared/packed/quantized forms |
| Linear algebra | matrix multiplication, transpose, triangular solves, LU, QR, Cholesky, determinant and inverse helpers |
| Convolution | geometry and channel descriptors |
| Initialization | initialization kinds, parameter validation and bounded parameter initialization |
| Signals | `Signal`, `Meta`, `Mode`, `NodeId` and `Tick` |
| Propagation | signal creation, validation, conversion and reinterpretation |
| Routing | bounded inbox aggregation and routing errors |
| Scratch memory | arenas, frames, pools, queues, typed storage, byte buffers, callbacks and alignment helpers |
| Synchronization | atomics, locks, async locks, wake state and ownership helpers |
| Cryptography | AES-256, GCM, HMAC-SHA-256/512, HKDF-SHA-256, SHA-256, SHA-512, DRBG, X25519 and Ed25519 primitives |
| Certificates | bounded DER/X.509 parsing helpers |
| Graph primitives | nodes, edges, delivery, edge data and transport laws |

## Public API

The crate root re-exports the central types:

```rust
use primaris::{
    Base, DType, Float, Layout,
    BF16, E4M3, E5M2, F16, F32, F64, TF32,
    ConvolutionChannels, ConvolutionGeometry,
    TensorLayout, TensorView,
};
```

The public modules are `primaris::math`, `primaris::activations` and
`primaris::scratch`. Tensor, signal, graph, routing, propagation, memory and
initializer implementations remain behind the crate façade while their APIs
stabilize.

## Module map

```text
src/
├── activations/     activation functions and guards
├── math/            numeric formats and mathematical operations
├── tensor/          tensor views, layouts and algorithms
├── scratch/         bounded storage, synchronization and cryptography
├── initializers/    parameter initialization
├── signal/          signal metadata and identifiers
├── propagation/     signal construction and validation
├── routing/         bounded signal aggregation
├── node/            node traits and node errors
├── edge/            edges, delivery and transport laws
├── memory/          node-memory primitives
└── base.rs          shared base abstraction
```

## Memory and safety model

- `#![no_std]` is enforced at the crate root.
- The crate declares no external Cargo dependencies.
- Callers own the backing memory supplied to views, arenas and scratch types.
- Capacity and shape checks return explicit errors, `Option`s or boolean
  failure indicators instead of allocating implicitly.
- Unsafe code is concentrated in low-level storage and cryptographic
  implementations; safety invariants must be preserved by wrappers.

## Using Primaris

```toml
[dependencies]
primaris = { path = "../primaris" }
```

Minimal `no_std` usage:

```rust
#![no_std]

use primaris::{DType, TensorLayout};

fn describe() -> (DType, TensorLayout<2>) {
    (DType::F32, TensorLayout::new([2, 2]))
}
```

Run `cargo doc --no-deps --open` for the generated API reference.

## Development

```bash
cargo check
cargo test
cargo clippy --all-targets -- -D warnings
cargo doc --no-deps
```

The tests cover foundations, numeric formats, activations, math, scratch
storage, frames, pools, typed storage, tensor layouts and tensor operations.
Changes to numeric or memory behaviour should include a focused regression test.

## Project documents

- [Contributing](CONTRIBUTING.md) — development rules and validation;
- [Security policy](SECURITY.md) — private vulnerability reporting;
- [Code of Conduct](CODE_OF_CONDUCT.md) — collaboration standards;
- [License](LICENSE) — full MIT license text.

## Publishing

The package is configured for crates.io and docs.rs through `Cargo.toml`.
Before publishing a release:

```bash
cargo package --allow-dirty
cargo publish --dry-run
cargo publish
```

The package contents can be inspected with:

```bash
cargo package --list
```

The GitHub repository is the parent `hardware` repository. Release tags should
use the crate version, for example `primaris-v0.4.0`, and the corresponding
entry should be recorded in [CHANGELOG.md](CHANGELOG.md).

## License

Copyright © 2026 Rayan.

Primaris and its documentation are licensed under the [MIT License](LICENSE).
Third-party material, if introduced, remains subject to its own license terms.
