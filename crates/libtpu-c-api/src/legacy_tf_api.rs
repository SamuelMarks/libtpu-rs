//! Legacy TensorFlow TPU C API entrypoints.
//!
//! Exports `TfTpu_*`, `TpuTopology_*`, `TpuProfiler_*`, `TpuEmbeddingEngine_*`, and `TpuDriver_*`.

/// Low-level `TpuDriver_*` C API and 28-slot `TpuDriverFn` vtable entrypoints.
///
pub mod driver;
/// Legacy TensorFlow TPU embedding engine (`TpuEmbeddingEngine*`) C API entrypoints.
///
pub mod embedding;
/// Legacy TensorFlow TPU profiler (`TpuProfiler_*`) C API entrypoints.
///
pub mod profiler;
/// Legacy TensorFlow TPU runtime, status, and compilation C API entrypoints.
///
pub mod runtime;
/// Legacy TensorFlow TPU topology and mesh state C API entrypoints.
///
pub mod topology;

#[allow(clippy::wildcard_imports)]
use super::*;

pub use driver::*;
pub use embedding::*;
pub use profiler::*;
pub use runtime::*;
pub use topology::*;

/// Unit tests for the legacy TensorFlow TPU and `TpuDriver` C ABI (`53` exported symbols).
///
#[cfg(test)]
#[allow(clippy::indexing_slicing)]
#[cfg_attr(coverage_nightly, coverage(off))]
mod tests;
