//! Unit tests for the legacy TensorFlow TPU and `TpuDriver` C ABI (`53` exported symbols).

#![allow(clippy::too_many_lines, unused_imports)]

#[allow(clippy::wildcard_imports)]
use super::*;

/// Unit tests for legacy `TfTpu_*`, `TpuTopology_*`, `TpuEmbeddingEngine_*`, and `TpuDriverFn`.
///
mod driver_topology_tests;
/// Unit tests for JAX, `TorchTPU`, and TensorFlow `libtpu==0.0.54` C ABI lifecycles.
///
mod framework_0_0_54_tests;
