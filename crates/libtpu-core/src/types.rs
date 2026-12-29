//! Strongly-typed TPU domain primitives re-exported 1:1 from [`libtpu_types::types`].

pub use crate::hal::emulator::SimdIsaLevel;
pub use libtpu_types::monotonic_clock::{
    MonotonicClockCallback, MonotonicInstant, monotonic_clock_nanos_portable,
    register_wasm_monotonic_clock_fn, registered_wasm_monotonic_clock_fn,
};
pub use libtpu_types::types::element::{
    IronwoodSparseCoreV3SortDedupDescriptor, IronwoodStochasticRoundingMode,
    validate_ironwood_silicon_csr_status,
};
pub use libtpu_types::types::*;
pub use libtpu_types::types::{
    address, element, enums, hardware, ids, provenance, shape, silicon, v055, web_wgsl,
};
