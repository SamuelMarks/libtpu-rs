//! Strongly-typed TPU domain primitives re-exported 1:1 from [`libtpu_types::types`].

pub use crate::hal::emulator::SimdIsaLevel;
pub use libtpu_types::types::element::{
    IronwoodSparseCoreV3SortDedupDescriptor, IronwoodStochasticRoundingMode,
    validate_ironwood_silicon_csr_status,
};
pub use libtpu_types::types::*;
pub use libtpu_types::types::{address, element, enums, hardware, ids, shape, silicon};
