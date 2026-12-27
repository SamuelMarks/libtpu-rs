//! Foundational strongly-typed TPU domain primitives and the unified [`LibTpuError`] model.
//!
//! Zero-`build.rs` leaf workspace crate providing all `#[repr(transparent)]` `derive_more`
//! identifiers, hardware memory addresses, `ElementType` scalar/MXFP codecs, 3D torus coordinates,
//! and the single `<= 96`-byte [`LibTpuError`] enum shared across all `libtpu-rs` crates.

#![cfg_attr(all(test, coverage_nightly), feature(coverage_attribute))]

pub mod error;
pub mod monotonic_clock;
pub mod types;

pub use error::{LibTpuError, LibTpuResult};
pub use monotonic_clock::{
    MonotonicClockCallback, MonotonicInstant, monotonic_clock_nanos_portable,
    register_wasm_monotonic_clock_fn, registered_wasm_monotonic_clock_fn,
};
pub use types::*;
